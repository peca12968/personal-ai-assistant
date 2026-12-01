"""Generate and verify application, approval, and access statements on the local model."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
from pathlib import Path
import re
from unittest.mock import patch

from assistant import idle_learning, learned_models
from assistant.acceptance import strict_json
from assistant.local_worker import request_messages
from scripts.learning import train_translation_preference as parent, translation_access_cases as fixtures
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


PHASES = ('base','parent','fit','reload')
RECIPE = {**parent.RECIPE, 'steps':264, 'rate':0.000035, 'max_sequence_tokens':704}
READ, TRAINER, ASSETS = parent.READ, parent.TRAINER, parent.ASSETS
PROHIBITED = {
    'apply': r'\bapprove\w*\b|open\w*\b.{0,24}\bfor use\b|allow\w*\b.{0,25}\b(?:access|use)\b',
    'approve': r'\b(?:open|accept|receiv)\w*\b.{0,16}\bapplications?\b|open\w*\b.{0,26}\bfor use\b',
    'use': r'\b(?:applications?|requests?|approval)\b',
}
THRESHOLDS = {'scoped_phase':48, 'missing':5, 'retention_losses':0}


def source(reference):
    plan, source_suite, _ = parent.inputs(reference)
    fit, reload = (READ(reference / f'{stage}.json') for stage in ('fit','reload'))
    old_recognition, raw = (READ(reference / name) for name in ('reload-recognition.json','retention-answers.json'))
    if (any(row['status']!='complete' or row['plan']!=digest(plan) for row in (fit,reload))
            or fit['weights']!=reload['weights'] or fit['recognition']!=reload['recognition']
            or fit['files']!={name:file_hash(reference/'candidate'/name) for name in ASSETS}
            or reload['retention']!=digest(raw) or reload['recognition']!=digest(old_recognition)):
        raise ValueError('舊適配器、原答或兩種選項順序無法核對。')
    original = source_suite['evaluation']
    recognition = [row for row in original if row['id'].startswith('recognition/')]
    retention = [row for row in original if not row['id'].startswith('recognition/')]
    return plan,source_suite,fit,recognition,old_recognition,retention,raw


def evaluation_rows(selection):
    main = list(fixtures.cases(fixtures.HELD,'fresh',selection)) + list(fixtures.cases(fixtures.EARLIER,'earlier',selection))
    assisted = []
    for row in main:
        if row['form']=='scoped':
            text = row['prompt']+fixtures.SECOND_GUIDE
            messages = request_messages({'schema':'local_inference_request_v1','prompt':text,'selection':selection})
            assisted.append({**row,'id':row['id']+'/assisted','form':'assisted','prompt':text,'messages':messages})
    return main+assisted


def build(reference):
    plan,previous,weights,recognition,old_recognition,retention,raw=source(reference)
    selection=plan['selection']
    train=list(fixtures.cases(fixtures.TRAIN,'train',selection))
    replay=[r for r in previous['train'] if r['id'].startswith('replay/')]
    replay += [r for r in previous['train'] if r['id'].startswith('train/') and r.get('pair')][:16]
    evaluation=evaluation_rows(selection)
    suite={'train':train+replay,'anchors':previous['anchors'],'evaluation':evaluation+recognition+retention}
    TRAINER.check_split(suite)
    new_ids={row['id'] for row in evaluation}
    if ((len(train),len(replay),len(evaluation),len(recognition),len(retention))!=(80,52,112,56,184)
            or len(new_ids)!=len(evaluation) or {row.get('place') for row in train}&{row.get('place') for row in evaluation}):
        raise ValueError('教材與驗收對象重疊，或配對數量不符。')
    material={'recognition':old_recognition,'retention':raw}
    sources=(Path(__file__),Path(fixtures.__file__),Path(parent.__file__))
    config={'reference':reference.name,'source':digest(plan),'selection':selection,'checkpoint':digest(weights),
            'adapter_files':weights['files'],'weights':weights['weights'],'suite':digest(suite),'material':digest(material),
            'recipe':RECIPE,'thresholds':THRESHOLDS,'sources':{p.name:file_hash(p) for p in sources}}
    return config,suite,material


def supervised(tok,row):
    import torch

    prompt=TRAINER.tokens(tok,row)
    ids=tok.encode(row['expected'],add_special_tokens=False)+[tok.eos_token_id]
    if not prompt or len(prompt)+len(ids)>RECIPE['max_sequence_tokens']:
        raise ValueError('教材加完整角色指引超出本輪長度。')
    return torch.tensor([prompt+ids[:-1]],device='cuda'),torch.tensor(ids,device='cuda')


def prepare(folder,reference):
    from transformers import AutoTokenizer

    plan,suite,material=build(reference)
    base,_=learned_models.verify_assets(plan['selection'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    limit=max(len(TRAINER.tokens(tok,row))+len(tok.encode(row['expected'],add_special_tokens=False))+1
              for rows in suite.values() for row in rows)
    if limit>RECIPE['max_sequence_tokens']:
        raise ValueError(f'最長 {limit} 詞元，超出研究長度。')
    folder.mkdir(exist_ok=False)
    for key,data in (('plan',plan),('suite',suite),('material',material)):
        save(folder/f'{key}.json',data)
    print('training',len(suite['train']),'evaluation',len(suite['evaluation']),'max tokens',limit,flush=True)


def inputs(folder):
    plan=READ(folder/'plan.json')
    data=build(local_folder(plan['reference']))
    if any(READ(folder/f'{name}.json')!=expected for name,expected in zip(('plan','suite','material'),data,strict=True)):
        raise ValueError('實驗內容或記錄不同。')
    return data


def read_answer(tok,case,raw):
    if raw['id']!=case['id'] or raw['input_sha256']!=digest(TRAINER.tokens(tok,case)):
        raise ValueError('原始推論輸入不同。')
    text=tok.decode(raw['generated'],skip_special_tokens=True).strip()
    return text, bool(raw['generated'] and raw['generated'][-1]==tok.eos_token_id)


def line(answer):
    try:
        obj=strict_json(answer)
    except ValueError:
        return None
    text=obj.get('translation') if isinstance(obj,dict) and set(obj)=={'translation'} else None
    return text if isinstance(text,str) and len(text.splitlines())==1 and text.strip() else None


def grade(case,answer):
    if case['phase']=='missing':
        try:
            obj=strict_json(answer)
        except ValueError:
            obj=None
        q=obj.get('question') if isinstance(obj,dict) and set(obj)=={'question'} else None
        question=(isinstance(q,str) and case['place'] in q and '申請' in q and '使用' in q
                  and bool(re.search(r'還是|或|哪|是否',q)))
        return {'complete':question, 'question':question}
    text=line(answer)
    definition=fixtures.PHASES[case['phase']]
    operation=re.search(definition[2],text,re.I) if text else None
    phase=bool(operation and not re.search(PROHIBITED[case['phase']],text,re.I))
    target=bool(text and re.search(case['place_match'],text,re.I) and not re.search(case['other_match'],text,re.I))
    facts=[re.search(p,text,re.I) for p in case['qualifiers']] if text else []
    complete_facts=bool(facts and all(facts))
    order=bool(phase and complete_facts and parent.parent.order_is_supported(text,facts,operation))
    return {'phase':phase,'target':target,'facts':complete_facts,'order':order,'complete':target and order}


def pool_of(tok,cases,raw):
    decoded={case['id']:read_answer(tok,case,r) for case,r in zip(cases,raw,strict=True)}
    pools=[]
    for case in cases:
        if case['category']!='fresh' or case['form']!='scoped':
            continue
        orig=case['id']
        versions={}
        for mode,key in (('daily',orig),('assisted',orig+'/assisted')):
            text,ended=decoded[key]
            if ended and (value:=line(text)):
                versions.setdefault(' '.join(value.casefold().split()),{'origin':mode,'text':value})
        ordered=list(versions.values())
        pools.append({'id':orig,'chinese':case['verified_zh'],'options':ordered,'case':case,
                      'daily_available':bool(ordered and ordered[0]['origin']=='daily')})
    return pools


def run(folder,phase):
    configure()
    plan,suite,material=inputs(folder)
    prior={n:READ(folder/f'{n}.json') for n in PHASES[:PHASES.index(phase)]}
    if any(row['status']!='complete' or row['plan']!=digest(plan) for row in prior.values()):
        raise ValueError('前階段未完成。')
    admitted=idle_learning.idle_sample()
    if admitted['idle_ms']<IDLE_MS:
        raise RuntimeError('目前未達十分鐘原生閒置。')
    with (folder/f'{phase}.started').open('x',encoding='utf8') as stream:
        json.dump(admitted,stream)
    receipt={'status':'interrupted','plan':digest(plan)}
    try:
        if any(importlib.metadata.version(package)!=version for package,version in EXPECTED_VERSIONS.items()):
            raise ValueError('本機學習套件版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with gpu_lease():
            base,_=learned_models.verify_assets(plan['selection'])
            torch.manual_seed(RECIPE['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
            model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
                use_safetensors=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
            if phase!='base':
                path=folder/'candidate' if phase=='reload' else local_folder(plan['reference'])/'candidate'
                files=prior['fit']['files'] if phase=='reload' else plan['adapter_files']
                expected=prior['fit']['weights'] if phase=='reload' else plan['weights']
                if files!={name:file_hash(path/name) for name in ASSETS}:
                    raise ValueError('適配器檔案不同。')
                model=PeftModel.from_pretrained(model,path,is_trainable=phase=='fit',local_files_only=True)
                if adapter_hash(model)!=expected:
                    raise ValueError('本機載入張量不符。')
            input_gate(admitted)
            evaluation=suite['evaluation']
            fresh=[row for row in evaluation if row['id'].startswith(('fresh/','earlier/')) and 'category' in row]
            held_indices={r['id'] for r in material['retention']}
            hold=[r for r in evaluation if r['id'] in held_indices]
            recognition=[r for r in evaluation if r['id'].startswith('recognition/')]
            with (patch.object(TRAINER,'RECIPE',RECIPE),patch.object(TRAINER,'supervised',supervised)):
                if phase=='fit':
                    TRAINER.fit(model,tok,suite,folder,admitted)
                    if adapter_hash(model)==plan['weights'] or len(READ(folder/'loss.json'))!=RECIPE['steps']:
                        raise ValueError('訓練更新未完成。')
                    receipt['files']={name:file_hash(folder/'candidate'/name) for name in ASSETS}
                generated=TRAINER.evaluate(model,tok,{'evaluation':fresh},folder,phase,admitted)
                receipt['generated']=digest(generated)
                if phase=='reload' and prior['fit']['generated']!=receipt['generated']:
                    raise ValueError('重載後的新題原答不同。')
                if phase in ('base','parent','reload'):
                    pools=pool_of(tok,fresh,generated)
                    save(folder/f'{phase}-pools.json',pools)
                    receipt['pools']=digest(pools)
                    receipt['ballots']=digest(parent.judge_pools(model,tok,pools,folder,phase,admitted))
                if phase=='reload':
                    classified=[]
                    for test in recognition:
                        input_gate(admitted)
                        vote=parent.options.rank(model,tok,test['prompt'],parent.fixtures.LABELS)
                        if vote['input_sha256']!=digest(TRAINER.tokens(tok,test)):
                            raise ValueError('保留選項收到的完整輸入不同。')
                        classified.append({'id':test['id'],**vote})
                    save(folder/'recognition.json',classified)
                    receipt['recognition']=digest(classified)
                    receipt['retention']=digest(TRAINER.evaluate(model,tok,{'evaluation':hold},folder,'retention',admitted))
            input_gate(admitted)
            inputs(folder)
            receipt.update(status='complete',weights=None if phase=='base' else adapter_hash(model))
    except BaseException as err:
        receipt.update(error_type=type(err).__name__,error=str(err))
        raise
    finally:
        save(folder/f'{phase}.json',receipt)


def selection_report(pools,ballots):
    rows=[]
    for pool,trial in zip(pools,ballots,strict=True):
        if pool['id']!=trial['id']:
            raise ValueError('候選池答案題號不符。')
        choices=pool['options']
        tested=[(r['a'],r['b'],parent.paired_winner(*(o['log_probabilities'] for o in r['orders']))) for r in trial['ballots']]
        expected=[(0,1)] if len(choices)==2 else []
        if [(a,b) for a,b,_ in tested]!=expected:
            raise ValueError('候選池比較不完整。')
        default=0 if pool['daily_available'] else None
        chosen=parent.select_index(len(choices),tested,default)
        good=[grade(pool['case'],json.dumps({'translation':r['text']},ensure_ascii=False))['complete'] for r in choices]
        rows.append({'id':pool['id'],'default':default is not None and good[default],'coverage':any(good),
                     'selected':chosen is not None and good[chosen],'choice':chosen,'replaced':chosen!=default})
    return {'total':len(rows),**{name:sum(r[name] for r in rows) for name in ('default','coverage','selected','replaced')},
            'lost':sum(r['default'] and not r['selected'] for r in rows),'rows':rows}


def score(folder):
    from transformers import AutoTokenizer

    plan,suite,material=inputs(folder)
    receipts={phase:READ(folder/f'{phase}.json') for phase in PHASES}
    if (any(r['status']!='complete' or r['plan']!=digest(plan) for r in receipts.values())
            or receipts['parent']['weights']!=plan['weights'] or receipts['fit']['weights']==plan['weights']
            or receipts['fit']['weights']!=receipts['reload']['weights']
            or receipts['fit']['files']!={name:file_hash(folder/'candidate'/name) for name in ASSETS}):
        raise ValueError('參數來源或獨立重載未驗證。')
    base,_=learned_models.verify_assets(plan['selection'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    fresh=[r for r in suite['evaluation'] if 'category' in r]
    totals={}
    for phase in ('base','parent','reload'):
        raw=READ(folder/f'{phase}-answers.json')
        pools=READ(folder/f'{phase}-pools.json')
        ballots=READ(folder/f'{phase}-ballots.json')
        if (digest(raw)!=receipts[phase]['generated'] or digest(pools)!=receipts[phase]['pools']
                or digest(ballots)!=receipts[phase]['ballots'] or pool_of(tok,fresh,raw)!=pools):
            raise ValueError('生成原答或候選池有變。')
        groups=defaultdict(lambda:defaultdict(int))
        examined=[]
        for case,result in zip(fresh,raw,strict=True):
            answer,ended=read_answer(tok,case,result)
            scores=grade(case,answer)
            final=scores if ended else dict.fromkeys(scores,False)
            group=f"{case['category']}/{case['form']}"
            examined.append({'id':case['id'],'answer':answer,'scores':final})
            for key in (group,group+'/'+case['phase']):
                groups[key]['total']+=1
                for name,met in final.items():
                    groups[key][name]+=met
        save(folder/f'{phase}-graded.json',examined)
        choice=selection_report(pools,ballots)
        totals[phase]={'generation':groups,'selection':choice}
        for group in ('fresh/scoped','fresh/explicit','fresh/missing','fresh/assisted','earlier/explicit'):
            print(phase,group,dict(groups[group]),flush=True)
        print(phase,'selection',{k:v for k,v in choice.items() if k!='rows'},flush=True)
    legacy=READ(folder/'retention-answers.json')
    ranked=READ(folder/'recognition.json')
    recent=receipts['reload']
    if digest(legacy)!=recent['retention'] or digest(ranked)!=recent['recognition']:
        raise ValueError('保留題原始紀錄不同。')
    by_id={r['id']:r for r in suite['evaluation']}
    retention=defaultdict(lambda:{'total':0,'baseline':0,'candidate':0,'lost':0})
    for old,new in zip(material['retention'],legacy,strict=True):
        case=by_id[old['id']]
        before,after=(parent.parent.evaluate_one(tok,case,raw)['scores']['complete'] for raw in (old,new))
        name='legacy/'+case['group'] if case['id'].startswith('legacy/') else case['mode']
        tag=retention[name]
        tag['total']+=1
        tag['baseline']+=before
        tag['candidate']+=after
        tag['lost']+=before and not after
    recog=[r for r in suite['evaluation'] if r['id'].startswith('recognition/')]
    old_rank,new_rank=(parent.recognition_report(recog,r)['all'] for r in (material['recognition'],ranked))
    gates={'scope_translation':totals['reload']['generation']['fresh/scoped']['phase']+
           totals['reload']['generation']['fresh/explicit']['phase']>=THRESHOLDS['scoped_phase'],
           'missing':totals['reload']['generation']['fresh/missing']['complete']>=THRESHOLDS['missing'],
           'retention':sum(r['lost'] for r in retention.values())<=THRESHOLDS['retention_losses']}
    save(folder/'scores.json',{'arms':totals,'retention':retention,'recognition':[old_rank,new_rank],'gates':gates})
    print('retention',dict(retention),flush=True)
    print('recognition',old_rank,new_rank,'gates',gates,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare',*PHASES,'score'))
    cli.add_argument('name')
    cli.add_argument('--reference',default='translation-preference-20261125')
    args=cli.parse_args()
    folder=local_folder(args.name)
    if args.phase=='prepare':
        prepare(folder,local_folder(args.reference))
    elif args.phase=='score':
        score(folder)
    else:
        run(folder,args.phase)
