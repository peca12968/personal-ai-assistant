"""Continue local repair training with complete uses and action-level retention checks."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from unittest.mock import patch

from assistant import learned_models
from assistant.acceptance import strict_json
from scripts.learning import full_use_cases as cases, train_repair_actions as prior, translation_action_audit as audit
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


REFERENCE='repair-actions-20261125'
RECIPE={**prior.RECIPE,'steps':256,'rate':0.000035}
THRESHOLDS={'complete_use':8,'action_complete':12,'old_action_repaired':2,'retention_losses':0}
AUDITS={'retain/legacy/fresh/batch/explicit':'print','retain/legacy/earlier/finished-layout/explicit':'public'}
continuation,trainer,terms,read=prior.continuation,prior.trainer,prior.terms,prior.read


def source_evidence():
    root=local_folder(REFERENCE)
    plan,suite=prior.inputs(root)
    fit,direct=continuation.result(root,'fit',plan)
    reload,answers=continuation.result(root,'reload',plan)
    assets=read(root/'candidate-assets.json')
    if (fit['weights']==plan['starting_adapter']['weights'] or fit['weights']!=reload['weights'] or direct!=answers
            or assets!=prior.candidate_files(root,plan) or len(read(root/'loss.json'))!=prior.RECIPE['steps']):
        raise ValueError('來源實驗的適配器與原答不同。')
    _,_,_,base,_=prior.source_evidence()
    return plan,suite,assets,answers,base


def build():
    origin,previous,assets,answers,base=source_evidence()
    selection=origin['model']
    raw_train=list(cases.sense.rows(cases.sense.TRAIN,'train',selection))
    raw_eval=list(cases.sense.rows(cases.sense.FRESH,'fresh',selection))+list(cases.sense.rows(cases.sense.KNOWN,'known',selection))
    train=[cases.use_record(r,selection) for r in raw_train if r['state']!='missing']
    train.extend(cases.action_rows(cases.TRAIN,'train',selection))
    train.extend(r for r in previous['train'] if r['id'].startswith('replay/'))
    for index, scene in enumerate(cases.sense.TRAIN):
        train.extend(r for r in previous['train'] if r['kind']=='extract' and r['scene']==scene.name
                     and r['wording']=='reverse' and r['state'] in (index%2,'missing'))
    evaluation=[cases.use_record(r,selection) for r in raw_eval if r['state']!='missing']
    evaluation.extend(cases.action_rows(cases.HELD,'fresh',selection))
    evaluation.extend({**r,'id':'retest/'+r['id'],'prior_kind':r['kind'],'kind':'retest'} for r in previous['evaluation'])
    suite={'train':train,'anchors':previous['anchors'],'evaluation':evaluation}
    trainer.check_split(suite)
    if len(train)!=128 or len(evaluation)!=228 or len({r['id'] for r in evaluation})!=228:
        raise ValueError('樣本數或識別碼不同。')
    labels={r['label'] for r in train if r['kind']=='record'}
    if labels & {r['label'] for r in evaluation if r['kind']=='record'}:
        raise ValueError('完整紀錄組含有驗收別名。')
    for row in train+evaluation:
        if row['kind'] in ('action','record') and not grade(row,row['expected'])['complete']:
            raise ValueError(f'預期答案未通過本規約 {row["id"]}。')
    path=local_folder(REFERENCE)/'candidate'
    files=(Path(__file__),Path(cases.__file__),Path(audit.__file__))
    return {'model':selection,'starting_adapter':{'path':str(path),'weights':assets['weights']},'source':digest(origin),
            'starting_files':assets['files'],'prior_answers':digest(answers),'original_answers':digest(base),
            'recipe':RECIPE,'thresholds':THRESHOLDS,'audits':AUDITS,'suite':digest(suite),
            'sources':{p.name:file_hash(p) for p in files}},suite,answers,base


def grade(row,text):
    if row['kind']=='record':return prior.prior.grade(row,text)
    if row['kind']=='retest':
        original=row['id'].removeprefix('retest/')
        fields=prior.grade({**row,'id':original,'kind':row['prior_kind']},text)
        if original in AUDITS:
            semantic=audit.audited_answer(text,AUDITS[original])
            return {**fields,'historical':fields['complete'],'semantic_action':semantic,'complete':fields['complete'] and semantic}
        return fields
    matching=audit.audited_answer(text,row['action'])
    try:
        data=strict_json(text)
    except ValueError:
        data=None
    translation=data.get('translation') if isinstance(data,dict) else None
    details=bool(isinstance(translation,str) and all(re.search(s,translation,re.I) for s in row['required']))
    return {'action':matching,'details':details,'complete':matching and details}


def inputs(folder):
    plan,suite,*_=build()
    if plan!=read(folder/'plan.json') or suite!=read(folder/'suite.json'):
        raise ValueError('固定題目或設定不同。')
    return plan,suite


def prepare(folder):
    from transformers import AutoTokenizer

    plan,suite,*_=build()
    base,_=learned_models.verify_assets(plan['model'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    longest=max(len(trainer.tokens(tok,r))+len(tok.encode(r['expected'],add_special_tokens=False))+1 for rows in suite.values() for r in rows)
    if longest>RECIPE['max_sequence_tokens']:raise ValueError('樣本長度超出規約。')
    folder.mkdir()
    save(folder/'plan.json',plan)
    save(folder/'suite.json',suite)
    print('training',len(suite['train']),'evaluation',len(suite['evaluation']),'max_tokens',longest,flush=True)


def candidate_files(folder,plan):
    fit,_=continuation.result(folder,'fit',plan)
    return {'weights':fit['weights'],'plan':digest(plan),'files':{n:file_hash(folder/'candidate'/n) for n in terms.ASSETS}}


def score(folder):
    from transformers import AutoTokenizer

    plan,suite,previous,base_rows=build()
    inputs(folder)
    old,first=continuation.result(folder,'baseline',plan)
    fit,in_memory=continuation.result(folder,'fit',plan)
    reload,last=continuation.result(folder,'reload',plan)
    if (old['weights']!=plan['starting_adapter']['weights'] or old['weights']==fit['weights'] or fit['weights']!=reload['weights']
            or in_memory!=last or read(folder/'candidate-assets.json')!=candidate_files(folder,plan)
            or len(read(folder/'loss.json'))!=RECIPE['steps']):
        raise ValueError('參數更新、獨立重載或保存結果不同。')
    base,_=learned_models.verify_assets(plan['model'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    earlier={r['id']:r for r in previous}
    unadapted={r['id']:r for r in base_rows}
    report=[]; oldest_losses=[]; before_losses=[]
    totals=defaultdict(lambda:defaultdict(lambda:{'total':0,'before':0,'after':0,'lost':0}))
    for row,a,b in zip(suite['evaluation'],first,last,strict=True):
        name=row['id']
        original=name.removeprefix('retest/')
        prompt_hash=digest(trainer.tokens(tok,row))
        if row['kind']=='retest':
            earlier_row=earlier[original]
            if earlier_row['input_sha256']!=prompt_hash or earlier_row['generated']!=a['generated']:
                raise ValueError('起始權重的舊題原答未能重現。')
        record={'id':name}
        for role,output in (('before',a),('after',b)):
            if output['id']!=name or output['input_sha256']!=prompt_hash:
                raise ValueError('完整輸入違反凍結題本。')
            ids=output['generated']
            text=tok.decode(ids,skip_special_tokens=True).strip()
            fields=grade(row,text)
            if not ids or ids[-1]!=tok.eos_token_id:fields=dict.fromkeys(fields,False)
            record[role]={'text':text,'scores':fields}
        if row['kind']=='retest':
            if record['before']['scores']['complete'] and not record['after']['scores']['complete']:before_losses.append(name)
            saved=unadapted.get(original.removeprefix('retain/')) if original.startswith('retain/') else None
            if saved:
                if saved['input_sha256']!=prompt_hash:raise ValueError('更早的原始輸入不同。')
                ids=saved['generated']
                good=ids and ids[-1]==tok.eos_token_id and grade(row,tok.decode(ids,skip_special_tokens=True).strip())['complete']
                if good and not record['after']['scores']['complete']:oldest_losses.append(name)
        category='/'.join(name.split('/')[:2]) if row['kind']!='retest' else '/'.join(name.split('/')[:4])
        for key,value in record['before']['scores'].items():
            final=record['after']['scores'][key]
            entry=totals[category][key]
            entry['total']+=1; entry['before']+=value; entry['after']+=final; entry['lost']+=value and not final
        report.append(record)
    audited={d['id']:d for d in report if d['id'].removeprefix('retest/') in AUDITS}
    gates={'complete_use':totals['record/fresh']['complete']['after']>=THRESHOLDS['complete_use'],
           'action_complete':totals['action/fresh']['complete']['after']>=THRESHOLDS['action_complete'],
           'old_action_repaired':sum(d['after']['scores']['semantic_action'] for d in audited.values())>=THRESHOLDS['old_action_repaired'],
           'retention':len(before_losses)<=THRESHOLDS['retention_losses'] and not oldest_losses}
    save(folder/'graded.json',report)
    save(folder/'scores.json',{'groups':totals,'audited':audited,'previous_losses':before_losses,
                              'original_losses':oldest_losses,'gates':gates,'graded':digest(report)})
    for tag in ('record/fresh','record/known','action/fresh'):print(tag,dict(totals[tag]),flush=True)
    print('Retained losses',before_losses,'older losses',oldest_losses,'gates',gates,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare',*continuation.STAGES,'score'))
    parser.add_argument('name')
    args=parser.parse_args(); folder=local_folder(args.name)
    if args.phase=='prepare':prepare(folder)
    elif args.phase=='score':score(folder)
    else:
        plan,_=inputs(folder)
        if args.phase=='reload' and read(folder/'candidate-assets.json')!=candidate_files(folder,plan):raise ValueError('已保存的適配器檔案不同。')
        with (patch.object(continuation.approvals,'RECIPE',RECIPE),patch.object(continuation.approvals,'fit',trainer.fit),
              patch.object(continuation.approvals.prior,'evaluate',trainer.evaluate),patch.object(trainer,'RECIPE',RECIPE),
              patch.object(trainer,'supervised',terms.supervised),patch.object(terms,'RECIPE',RECIPE)):
            continuation.run(folder,args.phase,inputs)
        if args.phase=='fit':save(folder/'candidate-assets.json',candidate_files(folder,plan))


if __name__=='__main__':
    main()
