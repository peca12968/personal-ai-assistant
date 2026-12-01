"""Train and verify longer record histories while preserving confirmed preferences."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import checkpoint_study as worker, continue_verified_lora as lora
from scripts.learning import long_record_cases as cases, train_conflict_retention as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read = worker.read


def build(reference):
    old_plan, old_suite = prior.inputs(reference)
    recovery = reference / 'recovered'
    restored, original = lora.result(recovery,'after-reload',old_plan)
    proof = read(recovery/'plan.json')
    prefix = read(reference/'fit-answers.json')
    if (restored['recovery_proof']!=digest(proof) or proof['study']!=digest(old_plan)
            or len(prefix)!=proof['future_after'] or original[:len(prefix)]!=prefix
            or any(file_hash(reference/name)!=fingerprint for name,fingerprint in proof['sources'].items())):
        raise ValueError('前一權重的獨立重載證據不符。')
    held = [(case,reply) for case,reply in zip(old_suite['evaluation'],original,strict=True)
            if case['group'] in ('general','earlier/fresh-retention/personal','mixed-answer','mixed-ask','new/delivery-conflict')
            or case['id'].startswith('retention-holdout/')
            or (case['id'].startswith('delivery-holdout/') and case['form']=='json' and not case['needs_question'])]
    if len(held)!=188 or any(row['id']!=reply['id'] for row,reply in held):
        raise ValueError('既有驗收輸入或對照回答不能逐題對照。')
    replay=[row for row in old_suite['train'] if row['id'].startswith('retention-train/')]
    replay.extend([row for row in old_suite['train'] if row['id'].startswith('revision-train/')][:14])
    train=[{**row,'id':'history-train/'+row['id']} for row in cases.cases()]
    fresh=[{**row,'id':'history-holdout/'+row['id'],'group':'new/history-'+row['group']}
           for row in cases.cases(fresh=True)]
    suite={'train':train+replay,'anchors':old_suite['anchors'],'evaluation':[case for case,_ in held]+fresh}
    worker.trainer.approvals.check_split(suite)
    cached=[row for _,row in held]
    teacher=old_plan['personal_teacher']
    if teacher['files']!=worker.files(teacher['path']):
        raise ValueError('已驗證偏好教師的權重檔有異。')
    trained=reference/'candidate'
    plan={'reference':reference.name,'prior_plan':digest(old_plan),'prior_reload':digest(restored),
          'model':old_plan['model'],'personal_teacher':teacher,'starting_adapter':{
          'path':str(trained),'weights':restored['weights'],'files':worker.files(trained)},
          'suite':digest(suite),'cached':digest(cached),'recipe':worker.trainer.RECIPE,
          'trainer':worker.trainer.approvals.sources(),'sources':{p.name:file_hash(p) for p in
          (Path(__file__),Path(cases.__file__),Path(worker.__file__),Path(worker.trainer.__file__),Path(prior.__file__))}}
    return plan,suite,cached


def inputs(folder):
    plan=read(folder/'plan.json')
    rebuilt,suite,cached=build(local_folder(plan['reference']))
    if (rebuilt!=plan or suite!=read(folder/'suite.json') or cached!=read(folder/'old-answers.json')):
        raise ValueError('計畫、教材或起始來源變更。')
    return plan,suite


def fresh_inputs(folder):
    plan,suite=inputs(folder)
    return plan,{**suite,'evaluation':[row for row in suite['evaluation'] if row['id'].startswith('history-holdout/')]}


def prepare(folder,reference):
    plan,suite,cached=build(reference)
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',plan)
    save(folder/'suite.json',suite)
    save(folder/'old-answers.json',cached)


def score(folder,attempt):
    from transformers import AutoTokenizer

    plan,suite=inputs(folder)
    baseline,current=lora.result(folder,'baseline',plan)
    saved=worker.verified_checkpoint(folder,plan)
    reloaded,final=lora.result(folder,f'reload-{attempt}',plan)
    if (baseline['weights']!=plan['starting_adapter']['weights'] or reloaded['weights']!=saved['weights']
            or reloaded['checkpoint']!=digest(saved)):
        raise ValueError('載入權重或評測結果與已保存訓練證據不符。')
    base,_=learned_models.verify_assets(plan['model'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    results={}
    before=set()
    grader=prior.prior.prior.prior.outcome
    for mode,rows in [('baseline',read(folder/'old-answers.json')+current),('reloaded',final)]:
        counts,pairs,details=defaultdict(Counter),defaultdict(list),[]
        for case,row in zip(suite['evaluation'],rows,strict=True):
            ids,key=row['generated'],case['id']
            if not ids or key!=row['id'] or row['input_sha256']!=digest(worker.trainer.approvals.prior.tokens(tok,case)):
                raise ValueError('原答和模型實際輸入無法核對。')
            answer=tok.decode(ids,skip_special_tokens=True).strip()
            ok=ids[-1]==tok.eos_token_id and grader(case,answer)
            if ok and mode=='baseline':
                before.add(key)
            labels={case['group']}
            if key.startswith('history-holdout/'):
                labels.add('new/'+case['form'])
                pairs[key.rsplit('-',1)[0]].append(ok)
            if key.startswith('delivery-holdout/') and case['form']=='json' and not case['needs_question']:
                labels.add('prior/json-exact')
            for label in labels:
                counts[label].update(total=1,correct=ok,lost=key in before and not ok)
            details.append({'id':key,'answer':answer,'correct':ok})
        if len(pairs)!=20 or any(len(pair)!=2 for pair in pairs.values()):
            raise ValueError('兩種交付形式配對不完整。')
        counts['new/both']=dict(total=20,correct=sum(map(all,pairs.values())))
        results[mode]=dict(counts)
        save(folder/f'{mode}-graded.json',details)
    save(folder/'scores.json',results)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','baseline','fit','reload','score'))
    parser.add_argument('name')
    parser.add_argument('--reference',default='conflict-retention-20261124')
    parser.add_argument('--attempt',type=int,choices=range(1,10),default=1)
    args=parser.parse_args()
    folder=local_folder(args.name)
    if args.stage=='prepare':
        prepare(folder,local_folder(args.reference))
    elif args.stage=='baseline':
        lora.run(folder,args.stage,fresh_inputs)
    elif args.stage=='score':
        report=score(folder,args.attempt)
        for key,row in report['reloaded'].items():
            print(key,report['baseline'][key]['correct'],row)
    else:
        worker.run(folder,args.stage,inputs,attempt=args.attempt)
