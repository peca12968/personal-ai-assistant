"""Compare bilingual choices in both orders, train a judge, and rerank real output pools."""
import argparse
from collections import defaultdict
import importlib.metadata
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

from assistant import idle_learning, learned_models
from assistant.acceptance import strict_json
from scripts.learning import binding_option_scores as options, train_translation_actions as parent
from scripts.learning import translation_preference_cases as fixtures
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


PHASES = ('base', 'parent', 'fit', 'reload')
RECIPE = {**parent.RECIPE, 'steps': 224, 'rate': 0.000035}
MARGIN = 0.12
MIN_PAIRS = 22
MIN_DELIVERY_GAIN = 2
READ = parent.parent.read
TRAINER = parent.parent.trainer
RECEIPTS = parent.parent.receipts
ASSETS = parent.parent.ASSETS


def source_evidence(reference):
    plan, suite, cached, _ = parent.inputs(reference)
    fit, practiced = RECEIPTS.result(reference, 'fit', plan)
    final, reloaded = RECEIPTS.result(reference, 'reload', plan)
    baseline, initial = RECEIPTS.result(reference, 'baseline', plan)
    if (fit['weights'] != final['weights'] or practiced != reloaded[:len(practiced)]
            or baseline['weights'] != plan['starting_weights']
            or fit['files'] != {name: file_hash(reference / 'candidate' / name) for name in ASSETS}):
        raise ValueError('來源適配器與已重載原答不符。')
    staged = reference / 'staged'
    stage_plan, stage_rows = (READ(staged / (name + '.json')) for name in ('plan', 'suite'))
    if (stage_plan['study'] != digest(plan) or stage_plan['reloaded'] != digest(final)
            or stage_plan['inputs'] != digest(stage_rows) or len(stage_rows) != 24):
        raise ValueError('分段候選來源不同。')
    inputs = {}
    for state, weights in (('base', None), ('candidate', final['weights'])):
        raw = READ(staged / f'{state}-answers.json')
        receipt = READ(staged / f'{state}-receipt.json')
        if receipt != {'inputs': digest(stage_plan), 'weights': weights, 'answers': digest(raw)}:
            raise ValueError('分段候選原始輸出有變動。')
        inputs[state] = raw
    return plan, suite, fit, reloaded, initial, cached, stage_rows, inputs


def freeze(reference):
    origin, suite, weights, reloaded, initial, cached, staged, stage_rows = source_evidence(reference)
    training = list(fixtures.presentations(fixtures.training(), 'train'))
    recognition = list(fixtures.presentations(fixtures.HELD, 'recognition'))
    replay = [r for r in suite['train'] if r['id'].startswith('replay/')]
    replay += [r for r in suite['train'] if r['id'].startswith('train/') and r['id'].endswith('/extract')][:12]
    fixed = {'train': training + replay, 'anchors': suite['anchors'], 'evaluation': recognition + suite['evaluation']}
    TRAINER.check_split(fixed)
    if ((len(training), len(replay), len(recognition), len(reloaded), len(initial)) != (80, 48, 56, 184, 72)
            or {r['chinese'] for r in training} & {r['chinese'] for r in recognition}):
        raise ValueError('教材、成對評估或保留題的數量不符。')
    material = {'retention': reloaded, 'before': initial + cached, 'staged_suite': staged, 'staged_answers': stage_rows}
    files = (Path(__file__), Path(parent.__file__), Path(fixtures.__file__), Path(options.__file__))
    plan = {'reference':reference.name, 'source':digest(origin), 'selection':origin['selection'],
            'checkpoint':digest(weights), 'weights':weights['weights'], 'files':weights['files'],
            'suite':digest(fixed), 'material':digest(material), 'recipe':RECIPE, 'margin':MARGIN,
            'min_pairs':MIN_PAIRS, 'min_delivery_gain':MIN_DELIVERY_GAIN,
            'sources':{path.name:file_hash(path) for path in files}}
    return plan, fixed, material


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, material = freeze(reference)
    # Each batch has one pass through the entire fixed curriculum plus a shuffled partial pass.
    if RECIPE['steps'] < len(suite['train']):
        raise ValueError('教材未納入完整更新批次。')
    base, _ = learned_models.verify_assets(plan['selection'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    longest = max(len(TRAINER.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > RECIPE['max_sequence_tokens']:
        raise ValueError('序列超出本次設定。')
    folder.mkdir(exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('material', material)):
        save(folder / f'{name}.json', value)
    print('examples', len(suite['train']), 'recognition', 56, 'retention', 184, 'max tokens', longest, flush=True)


def inputs(folder):
    saved = READ(folder / 'plan.json')
    frozen = freeze(local_folder(saved['reference']))
    if any(READ(folder / f'{name}.json') != content
           for name, content in zip(('plan', 'suite', 'material'), frozen, strict=True)):
        raise ValueError('凍結的教材、原答或來源已變動。')
    return frozen


def staged_translation(tok, row, raw):
    if raw['id'] != row['id'] or raw['input_sha256'] != digest(TRAINER.tokens(tok, row)):
        raise ValueError('分段原答與所屬題目不符。')
    if not raw['generated'] or raw['generated'][-1] != tok.eos_token_id:
        return None
    try:
        slots = strict_json(tok.decode(raw['generated'], skip_special_tokens=True).strip())
    except ValueError:
        return None
    if not isinstance(slots, dict) or set(slots) != {'first', 'second', 'action'}:
        return None
    if any(not isinstance(v, str) or not v.strip() or len(v.splitlines()) != 1 for v in slots.values()):
        return None
    first, second, action = (slots[k].strip().rstrip('.') for k in ('first','second','action'))
    return f'{action} only after checking {first} and {second}.'


def translated_line(tok, row, raw):
    result = parent.evaluate_one(tok, row, raw)
    if raw['generated'][-1] != tok.eos_token_id:
        return None
    try:
        obj = strict_json(result['answer'])
    except ValueError:
        return None
    if not isinstance(obj, dict) or set(obj) != {'translation'}:
        return None
    line = obj['translation']
    return line if isinstance(line, str) and len(line.splitlines()) == 1 and line.strip() else None


def make_pool(tok, cases, raw, material):
    prior = {key: {row['id']:row for row in material[key]} for key in ('before', 'retention', 'staged_suite')}
    stages = {phase: {row['id']:row for row in outputs} for phase, outputs in material['staged_answers'].items()}
    pools = []
    for row, answer in zip(cases, raw, strict=True):
        case_id = row['id']
        candidates = [('daily', translated_line(tok, row, answer))]
        candidates += [(key, translated_line(tok, row, prior[key][case_id])) for key in ('before', 'retention')]
        candidates += [(f'staged-{key}', staged_translation(tok, prior['staged_suite'][case_id], stage[case_id]))
                       for key, stage in stages.items()]
        distinct = {}
        active = None
        for origin, text in candidates:
            if text:
                folded = ' '.join(text.split()).casefold()
                if folded not in distinct:
                    distinct[folded] = {'origin': origin, 'text': text}
                if origin == 'daily':
                    active = folded
        pools.append({'id':case_id, 'case':row, 'chinese':f'{row["definition"]}後才{row["action_text"]}。',
                      'daily_available':active is not None, 'options':list(distinct.values())})
    return pools


def paired_winner(first_scores, reverse_scores):
    a, b = fixtures.LABELS
    direct = first_scores[a] - first_scores[b]
    reverse = reverse_scores[b] - reverse_scores[a]
    if min(direct, reverse) >= MARGIN:
        return 0
    if max(direct, reverse) <= -MARGIN:
        return 1
    return None


def select_index(count, judgements, default):
    wins = [0] * count
    for a, b, decision in judgements:
        if decision is not None:
            wins[(a, b)[decision]] += 1
    leaders = [i for i, total in enumerate(wins) if total == count - 1] if count > 1 else []
    return leaders[0] if len(leaders) == 1 else default


def judge_pools(model, tok, pools, folder, phase, admitted):
    result = []
    for pool in pools:
        ballots, choices = [], pool['options']
        for a, b in combinations(range(len(choices)), 2):
            left, right = (choices[i]['text'] for i in (a,b))
            input_gate(admitted)
            forward = options.rank(model,tok,fixtures.prompt(pool['chinese'],left,right),fixtures.LABELS)
            input_gate(admitted)
            reverse = options.rank(model,tok,fixtures.prompt(pool['chinese'],right,left),fixtures.LABELS)
            ballots.append({'a':a, 'b':b, 'orders':[forward,reverse]})
        result.append({'id':pool['id'], 'ballots':ballots})
        save(folder / f'{phase}-ballots.json', result)
    return result


def run(folder, phase):
    configure()
    plan, suite, material = inputs(folder)
    prior = {stage: READ(folder / f'{stage}.json') for stage in PHASES[:PHASES.index(phase)]}
    if any(receipt['status'] != 'complete' or receipt['plan'] != digest(plan) for receipt in prior.values()):
        raise ValueError('前一階段未完整。')
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('電腦尚未達到原生十分鐘閒置。')
    with (folder / f'{phase}.started').open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    receipt = {'status':'interrupted', 'plan':digest(plan)}
    try:
        if any(importlib.metadata.version(k) != v for k,v in EXPECTED_VERSIONS.items()):
            raise ValueError('本機 ML 套件版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with gpu_lease():
            base, _ = learned_models.verify_assets(plan['selection'])
            torch.manual_seed(RECIPE['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'':0}, attn_implementation='sdpa')
            if phase != 'base':
                reference = folder / 'candidate' if phase == 'reload' else local_folder(plan['reference']) / 'candidate'
                files = prior['fit']['files'] if phase == 'reload' else plan['files']
                expected = prior['fit']['weights'] if phase == 'reload' else plan['weights']
                if files != {name:file_hash(reference / name) for name in ASSETS}:
                    raise ValueError('本階段適配器檔案不同。')
                model = PeftModel.from_pretrained(model, reference, is_trainable=phase=='fit', local_files_only=True)
                if adapter_hash(model) != expected:
                    raise ValueError('本階段重載張量不同。')
            input_gate(admitted)
            recognition = [r for r in suite['evaluation'] if r['id'].startswith('recognition/')]
            retention = [r for r in suite['evaluation'] if not r['id'].startswith('recognition/')]
            natural = [r for r in retention if r['id'].startswith('fresh/') and r.get('mode')=='translate']
            with (patch.object(TRAINER,'RECIPE',RECIPE), patch.object(TRAINER,'supervised',parent.supervised)):
                if phase == 'fit':
                    TRAINER.fit(model,tok,suite,folder,admitted)
                    if adapter_hash(model) == plan['weights'] or len(READ(folder/'loss.json')) != RECIPE['steps']:
                        raise ValueError('接續更新未完成。')
                    receipt['files'] = {name:file_hash(folder/'candidate'/name) for name in ASSETS}
                if phase == 'base':
                    generated = TRAINER.evaluate(model,tok,{'evaluation':natural},folder,'daily',admitted)
                    pools = make_pool(tok,natural,generated,material)
                    save(folder/'pools.json',pools)
                    receipt.update(pools=digest(pools), daily=digest(generated))
                else:
                    pools = READ(folder/'pools.json')
                    if digest(pools)!=prior['base']['pools']:
                        raise ValueError('候選池凍結後有變動。')
                classified=[]
                model.eval()
                for test in recognition:
                    input_gate(admitted)
                    score=options.rank(model,tok,test['prompt'],fixtures.LABELS)
                    if score['input_sha256']!=digest(TRAINER.tokens(tok,test)):
                        raise ValueError('分類器收到的完整輸入不同。')
                    classified.append({'id':test['id'],**score})
                save(folder/f'{phase}-recognition.json',classified)
                receipt['recognition']=digest(classified)
                if phase == 'reload' and receipt['recognition'] != prior['fit']['recognition']:
                    raise ValueError('獨立重載的選項機率有變動。')
                if phase in ('base','parent','reload'):
                    receipt['ballots'] = digest(judge_pools(model,tok,pools,folder,phase,admitted))
                if phase == 'reload':
                    receipt['retention'] = digest(TRAINER.evaluate(model,tok,{'evaluation':retention},folder,'retention',admitted))
            input_gate(admitted)
            inputs(folder)
            receipt.update(status='complete',weights=None if phase=='base' else adapter_hash(model))
    except BaseException as err:
        receipt.update(error_type=type(err).__name__,error=str(err))
        raise
    finally:
        save(folder/f'{phase}.json',receipt)


def recognition_report(cases, replies):
    grouped=defaultdict(list)
    for expected, result in zip(cases,replies,strict=True):
        if expected['id'] != result['id'] or result['answer']!=options.winner(result['log_probabilities']):
            raise ValueError('選項分數或題號不同。')
        grouped[expected['pair']].append((expected['kind'],result['answer']==expected['expected']))
    totals=defaultdict(lambda:{'cases':0,'correct_both':0,'correct_presentations':0})
    for rows in grouped.values():
        if len(rows)!=2 or rows[0][0]!=rows[1][0]:
            raise ValueError('每組必須包含兩種位置。')
        for key in ('all',rows[0][0]):
            tag=totals[key]
            tag['cases']+=1
            tag['correct_both']+=all(ok for _,ok in rows)
            tag['correct_presentations']+=sum(ok for _,ok in rows)
    return dict(totals)


def delivery_report(pools, ballots):
    rows=[]
    for pool, entry in zip(pools,ballots,strict=True):
        candidates = pool['options']
        if entry['id']!=pool['id'] or [(v['a'],v['b']) for v in entry['ballots']]!=list(combinations(range(len(candidates)),2)):
            raise ValueError('候選比較題號或配對不同。')
        comparisons=[(r['a'],r['b'],paired_winner(*(a['log_probabilities'] for a in r['orders'])))
                     for r in entry['ballots']]
        default=0 if pool['daily_available'] else None
        chosen=select_index(len(candidates),comparisons,default)
        good=[parent.components(pool['case'],json.dumps({'translation':c['text']},ensure_ascii=False))['complete']
              for c in candidates]
        rows.append({'id':pool['id'],'default':default is not None and good[default],
                     'selected':chosen is not None and good[chosen], 'oracle':any(good),
                     'change':chosen!=default,'choice':chosen})
    return {'total':len(rows), **{k:sum(row[k] for row in rows) for k in ('default','selected','oracle','change')},
            'lost':sum(row['default'] and not row['selected'] for row in rows),
            'rescued':sum(not row['default'] and row['selected'] for row in rows), 'rows':rows}


def score(folder):
    from transformers import AutoTokenizer

    plan,suite,material=inputs(folder)
    receipts={phase:READ(folder/f'{phase}.json') for phase in PHASES}
    if (any(r['status']!='complete' or r['plan']!=digest(plan) for r in receipts.values())
            or receipts['parent']['weights']!=plan['weights'] or receipts['fit']['weights']==plan['weights']
            or receipts['fit']['weights']!=receipts['reload']['weights']
            or receipts['fit']['files']!={name:file_hash(folder/'candidate'/name) for name in ASSETS}):
        raise ValueError('參數來源或完整階段不符。')
    case=[r for r in suite['evaluation'] if r['id'].startswith('recognition/')]
    restore=[r for r in suite['evaluation'] if r not in case]
    base,_=learned_models.verify_assets(plan['selection'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    pools=READ(folder/'pools.json')
    daily=READ(folder/'daily-answers.json')
    natural=[r for r in restore if r['id'].startswith('fresh/') and r.get('mode')=='translate']
    if (digest(pools)!=receipts['base']['pools'] or digest(daily)!=receipts['base']['daily']
            or make_pool(tok,natural,daily,material)!=pools):
        raise ValueError('驗收候選池與凍結原答不符。')
    summaries={}
    for phase in ('base','parent','reload'):
        ranks,ballots=(READ(folder/f'{phase}-{name}.json') for name in ('recognition','ballots'))
        if digest(ranks)!=receipts[phase]['recognition'] or digest(ballots)!=receipts[phase]['ballots']:
            raise ValueError('選項機率或交付選擇有變動。')
        summaries[phase]={'recognition':recognition_report(case,ranks),'delivery':delivery_report(pools,ballots)}
        print(phase,summaries[phase]['recognition'],{k:v for k,v in summaries[phase]['delivery'].items() if k!='rows'},flush=True)
    output=READ(folder/'retention-answers.json')
    if digest(output)!=receipts['reload']['retention']:
        raise ValueError('保留題原答不同。')
    retention={}
    for row,old,new in zip(restore,material['retention'],output,strict=True):
        group=('legacy/'+row['group']+'/'+row.get('state','')) if row['id'].startswith('legacy/') else row['mode']
        counts=retention.setdefault(group,{'total':0,'parent':0,'candidate':0,'lost':0})
        before,after=(parent.evaluate_one(tok,row,r)['scores']['complete'] for r in (old,new))
        counts['total']+=1
        counts['parent']+=before
        counts['candidate']+=after
        counts['lost']+=before and not after
    run=summaries['reload']
    gates={'recognition':run['recognition']['all']['correct_both']>=MIN_PAIRS,
           'delivery':run['delivery']['rescued']>=MIN_DELIVERY_GAIN and not run['delivery']['lost'],
           'retention':not any(row['lost'] for row in retention.values())}
    save(folder/'scores.json',{'arms':summaries,'retention':retention,'gates':gates})
    print('retention',retention,flush=True)
    print('gates',gates,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare',*PHASES,'score'))
    cli.add_argument('name')
    cli.add_argument('--reference',default='translation-actions-20261125')
    args=cli.parse_args()
    folder=local_folder(args.name)
    if args.phase=='prepare':
        prepare(folder,local_folder(args.reference))
    elif args.phase=='score':
        score(folder)
    else:
        run(folder,args.phase)
