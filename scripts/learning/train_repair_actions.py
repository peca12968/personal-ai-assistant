"""Continue verified contextual repair weights and isolate source, action and wording errors."""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from assistant.acceptance import strict_json
from scripts.learning import continue_verified_lora as continuation, repair_action_cases as cases
from scripts.learning import train_repair_senses as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


RECIPE = {**prior.RECIPE,'steps':256,'rate':0.00004}
THRESHOLDS = {'source':20,'action':18,'render':8,'unknown':10,'retention_losses':0}
REFERENCE = 'repair-senses-20261125'
terms, trainer, read = prior.terms, prior.trainer, prior.terms.read


def source_evidence():
    root = local_folder(REFERENCE)
    plan = read(root/'plan.json')
    suite = read(root/'suite.json')
    if (plan['sources'] != prior.source_hashes() or suite != prior.make_suite(plan['selection'])
            or plan['suite'] != digest(suite) or plan['recipe'] != prior.RECIPE
            or plan['thresholds'] != prior.THRESHOLDS):
        raise ValueError('來源實驗的題本或規約不同。')
    learned_models.validate(plan['selection'])
    fit, answers = continuation.result(root,'fit',plan)
    reload, checked = continuation.result(root,'reload',plan)
    _, base = continuation.result(root,'baseline',plan)
    files = {name:file_hash(root/'candidate'/name) for name in terms.ASSETS}
    if (fit['weights'] != reload['weights'] or fit['initial'] == fit['weights'] or checked != answers
            or files != fit['files'] or len(read(root/'loss.json')) != prior.RECIPE['steps']):
        raise ValueError('來源適配器、參數更新或原答不同。')
    return plan,suite,fit,base,checked


def prepare_data():
    origin, previous, fit, previous_base, previous_reload = source_evidence()
    selection = origin['selection']
    parsed_train = previous['train']
    train = [cases.extract(r,selection) for r in parsed_train]
    train.extend(cases.render(r,selection) for r in parsed_train if r['wording']=='direct' and r['state']!='missing')
    for i, scene in enumerate(cases.senses.TRAIN):
        for r in parsed_train:
            if r['scene']==scene.name and r['wording']=='direct' and r['state'] in (i%2,'missing'):
                train.append({**r,'id':'replay/'+r['id'],'kind':'retain'})
    train.extend(cases.preservation(selection))
    prior_rows=previous['evaluation']
    contextual=[r for r in prior_rows if not r['id'].startswith('legacy/')]
    evaluation=[cases.extract(r,selection) for r in contextual]
    evaluation.extend(cases.render(r,selection) for r in contextual if r['wording']=='direct' and r['state']!='missing')
    evaluation.extend({**r,'id':'retain/'+r['id'],'kind':'retain'} for r in prior_rows)
    suite={'train':train,'anchors':previous['anchors'],'evaluation':evaluation}
    check_split(suite)
    files=(Path(__file__),Path(cases.__file__),Path(continuation.__file__))
    path=local_folder(REFERENCE)/'candidate'
    metadata={'model':selection,'starting_adapter':{'path':str(path),'weights':fit['weights']},
              'starting_files':fit['files'],'source_plan':digest(origin),'source_fit':digest(fit),
              'prior_base':digest(previous_base),'prior_reload':digest(previous_reload),
              'recipe':RECIPE,'thresholds':THRESHOLDS,'suite':digest(suite),
              'sources':{p.name:file_hash(p) for p in files}}
    return metadata,suite,previous_base,previous_reload


def grade(row,text):
    if row['kind']=='retain':
        return prior.grade({**row,'id':row['id'].removeprefix('retain/')},text)
    if row['kind']=='render' or row['state']=='missing':
        return prior.grade(row,text)
    try:
        data=strict_json(text)
    except ValueError:
        data=None
    shaped=isinstance(data,dict) and set(data)=={'evidence','action'} and type(data['evidence']) is int
    source=bool(shaped and data['evidence']==row['source'])
    exact=bool(source and isinstance(data['action'],str) and data['action'] and data['action'] in row['notes'][row['source']-1])
    decisive=bool(exact and row['clue'] in data['action'])
    return {'source':source,'literal':exact,'action':decisive,'complete':decisive}


def check_split(suite):
    trainer.check_split(suite)
    if (len(suite['train'])!=128 or len(suite['evaluation'])!=180
            or len({x['id'] for values in suite.values() for x in values})!=sum(map(len,suite.values()))):
        raise ValueError('研究題目數量或識別碼不同。')
    training={r['label'] for r in suite['train'] if r['kind']=='extract'}
    if training & {r['label'] for r in suite['evaluation'] if r['kind']=='extract'}:
        raise ValueError('訓練與驗收別名重疊。')
    for row in suite['train']+suite['evaluation']:
        if row['kind'] in ('extract','render') and not grade(row,row['expected'])['complete']:
            raise ValueError(f'預期提示不能逐字核對 {row["id"]}。')


def inputs(folder):
    plan,suite,*_=prepare_data()
    if plan!=read(folder/'plan.json') or suite!=read(folder/'suite.json'):
        raise ValueError('凍結的案例、參數或來源程式不同。')
    return plan,suite


def prepare(folder):
    from transformers import AutoTokenizer

    plan,suite,*_=prepare_data()
    base,_=learned_models.verify_assets(plan['model'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    maxlen=max(len(trainer.tokens(tok,r))+len(tok.encode(r['expected'],add_special_tokens=False))+1 for g in suite.values() for r in g)
    if maxlen>RECIPE['max_sequence_tokens']:
        raise ValueError('固定樣本長度超出研究規約。')
    folder.mkdir()
    save(folder/'plan.json',plan)
    save(folder/'suite.json',suite)
    print('training',len(suite['train']),'evaluation',len(suite['evaluation']),'max_tokens',maxlen,flush=True)


def candidate_files(folder,plan):
    receipt,_=continuation.result(folder,'fit',plan)
    return {'weights':receipt['weights'],'plan':digest(plan),
            'files':{name:file_hash(folder/'candidate'/name) for name in terms.ASSETS}}


def score(folder):
    from transformers import AutoTokenizer

    plan,suite,old_base,old_candidate=prepare_data()
    inputs(folder)
    before,first=continuation.result(folder,'baseline',plan)
    fit,direct=continuation.result(folder,'fit',plan)
    reload,last=continuation.result(folder,'reload',plan)
    if (before['weights']!=plan['starting_adapter']['weights'] or fit['weights']==before['weights']
            or fit['weights']!=reload['weights'] or direct!=last or len(read(folder/'loss.json'))!=RECIPE['steps']
            or read(folder/'candidate-assets.json')!=candidate_files(folder,plan)):
        raise ValueError('參數更新、重載或保存證據不同。')
    base,_=learned_models.verify_assets(plan['model'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    earlier={r['id']:(a,b) for r,a,b in zip([v for v in suite['evaluation'] if v['kind']=='retain'],old_base,old_candidate,strict=True)}
    metrics=defaultdict(lambda:defaultdict(lambda:{'total':0,'before':0,'after':0,'lost':0}))
    rows=[]
    older_lost=[]; repaired=[]
    for r,a,b in zip(suite['evaluation'],first,last,strict=True):
        prompt_hash=digest(trainer.tokens(tok,r))
        key=f'{r["kind"]}/{r["group"]}'
        if r['kind']=='extract': key+= '/missing' if r['state']=='missing' else '/confirmed'
        record={'id':r['id']}
        for label,output in (('before',a),('after',b)):
            if output['id']!=r['id'] or output['input_sha256']!=prompt_hash:
                raise ValueError('完整輸入或題號不符。')
            raw=output['generated']
            text=tok.decode(raw,skip_special_tokens=True).strip()
            judges=grade(r,text)
            if not raw or raw[-1]!=tok.eos_token_id:
                judges=dict.fromkeys(judges,False)
            record[label]={'text':text,'scores':judges}
        if r['id'] in earlier:
            older, prior_raw=earlier[r['id']]
            if any(v['id']!=r['id'].removeprefix('retain/') or v['input_sha256']!=prompt_hash for v in (older,prior_raw)) or a['generated']!=prior_raw['generated']:
                raise ValueError('重新推理的來源適配器和先前保留題紀錄不同。')
            tokens=older['generated']
            old=bool(tokens and tokens[-1]==tok.eos_token_id and grade(r,tok.decode(tokens,skip_special_tokens=True).strip())['complete'])
            new=record['after']['scores']['complete']
            if old and not new: older_lost.append(r['id'])
            if old and new and not record['before']['scores']['complete']: repaired.append(r['id'])
        for metric,value in record['before']['scores'].items():
            state=metrics[key][metric]
            new=record['after']['scores'][metric]
            state['total']+=1; state['before']+=value; state['after']+=new; state['lost']+=value and not new
        rows.append(record)
    confirmed=metrics['extract/fresh/confirmed']
    losses=sum(fields['complete']['lost'] for name,fields in metrics.items() if name.startswith('retain/'))
    gates={'source':confirmed['source']['after']>=THRESHOLDS['source'],
           'action':confirmed['action']['after']>=THRESHOLDS['action'],
           'render':metrics['render/fresh']['complete']['after']>=THRESHOLDS['render'],
           'unknown':metrics['extract/fresh/missing']['complete']['after']>=THRESHOLDS['unknown'],
           'retention':losses<=THRESHOLDS['retention_losses'] and not older_lost}
    save(folder/'graded.json',rows)
    save(folder/'scores.json',{'metrics':metrics,'older_lost':older_lost,'recovered':repaired,'gates':gates,'graded':digest(rows)})
    for name,fields in metrics.items():print(name,dict(fields),flush=True)
    print('Gates',gates,'prior base lost',older_lost,'recovered',repaired,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare',*continuation.STAGES,'score'))
    parser.add_argument('name')
    args=parser.parse_args()
    folder=local_folder(args.name)
    if args.phase=='prepare':
        prepare(folder)
    elif args.phase=='score':
        score(folder)
    else:
        plan,_=inputs(folder)
        if args.phase=='reload' and read(folder/'candidate-assets.json')!=candidate_files(folder,plan):
            raise ValueError('已保存的候選檔案不同。')
        with (patch.object(continuation.approvals,'RECIPE',RECIPE),patch.object(continuation.approvals,'fit',trainer.fit),
              patch.object(continuation.approvals.prior,'evaluate',trainer.evaluate),patch.object(trainer,'RECIPE',RECIPE),
              patch.object(trainer,'supervised',terms.supervised),patch.object(terms,'RECIPE',RECIPE)):
            continuation.run(folder,args.phase,inputs)
        if args.phase=='fit':
            save(folder/'candidate-assets.json',candidate_files(folder,plan))


if __name__=='__main__':
    main()
