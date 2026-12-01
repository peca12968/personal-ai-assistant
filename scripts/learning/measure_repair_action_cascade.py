"""Translate only quotations admitted from the confirmed record in the frozen study."""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import idle_learning, learned_models
from assistant.acceptance import strict_json
from scripts.learning import train_repair_actions as study
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import digest, file_hash
from scripts.learning.runtime import gpu_lease


def accepted_quote(row, answer):
    if row['kind']!='extract' or row['state']=='missing' or not study.grade(row,answer)['literal']:
        return None
    return strict_json(answer)['action']


def setup(folder):
    plan,suite=study.inputs(folder)
    rows=[r for r in suite['evaluation'] if r['kind']=='extract']
    manifest={'parent':digest(plan),'rows':digest(rows),'script':file_hash(Path(__file__))}
    return plan,suite,rows,manifest


def run(folder,phase):
    plan,suite,rows,manifest=setup(folder)
    destination=folder/'cascade'
    if phase=='prepare':
        destination.mkdir()
        save(destination/'plan.json',manifest)
        print('Frozen cascade cases:',len(rows),flush=True)
        return
    if study.read(destination/'plan.json')!=manifest:
        raise ValueError('兩段推理的固定輸入不同。')
    latest=study.read(folder/'graded.json')
    if digest(latest)!=study.read(folder/'scores.json')['graded']:
        raise ValueError('第一段評分摘要不同。')
    by_id={r['id']:r for r in latest}
    if phase=='before':
        path=plan['starting_adapter']['path']; weights=plan['starting_adapter']['weights']
    else:
        evidence=study.read(folder/'candidate-assets.json')
        if evidence!=study.candidate_files(folder,plan):raise ValueError('候選檔案不同。')
        path=folder/'candidate'; weights=evidence['weights']

    admitted=idle_learning.idle_sample()
    if admitted['idle_ms']<IDLE_MS:raise RuntimeError('尚未達到本機閒置門檻。')
    configure()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM,AutoTokenizer

    requests=[]
    record=[]
    original_by_id={r['id']:r for r in rows}
    for row in rows:
        first=by_id[row['id']][phase]
        quote=accepted_quote(row, first['text']) if first['scores'].get('literal') else None
        report={'id':row['id'],'first':first,'quote':quote,'translated':None,'complete':False}
        if row['state']=='missing':
            report['complete']=first['scores']['complete']
        else:
            previous='retain/'+row['id'].removeprefix('extract/')
            report['direct']=by_id[previous][phase]['scores']['complete']
        record.append(report)
        if quote:
            request=study.cases.render_prompt(row['label']+row['field'],quote)
            requests.append(study.cases.new_prompt({**row,'kind':'render'},plan['model'],request))
    save(destination/f'{phase}-inputs.json',requests)

    with gpu_lease():
        base,_=learned_models.verify_assets(plan['model'])
        torch.manual_seed(study.RECIPE['seed'])
        torch.set_num_threads(8)
        torch.cuda.set_per_process_memory_fraction(0.85)
        tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
            use_safetensors=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        model=PeftModel.from_pretrained(model,path,is_trainable=False,local_files_only=True)
        if adapter_hash(model)!=weights:raise ValueError('兩段研究的參數不同。')
        input_gate(admitted)
        with patch.object(study.trainer,'RECIPE',study.RECIPE):
            outputs=study.trainer.evaluate(model,tok,{'evaluation':requests},destination,phase,admitted)
        reports={row['id']:row for row in record}
        for row,item in zip(requests,outputs,strict=True):
            if item['id']!=row['id'] or item['input_sha256']!=digest(study.trainer.tokens(tok,row)):
                raise ValueError('翻譯段完整輸入不同。')
            decoded=tok.decode(item['generated'],skip_special_tokens=True).strip()
            report=reports[row['id']]
            report['translated']=decoded
            report['complete']=bool(item['generated'] and item['generated'][-1]==tok.eos_token_id
                                   and study.grade(row,decoded)['complete'])
        input_gate(admitted)
        learned_models.validate(plan['model'])
    groups=defaultdict(lambda:{'total':0,'complete':0,'direct':0,'admitted_quote':0,'decisive_quote':0})
    for report in record:
        row=original_by_id[report['id']]
        group=groups[row['group']+('/unknown' if row['state']=='missing' else '/confirmed')]
        group['total']+=1
        group['complete']+=report['complete']
        group['direct']+=bool(report.get('direct'))
        group['admitted_quote']+=report['quote'] is not None
        group['decisive_quote']+=bool(report['quote'] and row['clue'] in report['quote'])
    save(destination/f'{phase}-cascade.json',{'weights':weights,'plans':digest(manifest),'rows':record,'groups':groups})
    print(phase,dict(groups),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','before','after'))
    parser.add_argument('name')
    args=parser.parse_args()
    run(local_folder(args.name),args.phase)
