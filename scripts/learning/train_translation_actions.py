"""Continue a verified terminology adapter with paired action and qualifier changes."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
from pathlib import Path
import re
from unittest.mock import patch

from assistant import idle_learning, learned_models
from assistant.acceptance import strict_json
from scripts.learning import train_translation_terms as parent, translation_action_cases as fixtures
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


PHASES = ('baseline', 'fit', 'reload')
RECIPE = {**parent.RECIPE, 'steps': 200, 'rate': 0.000035, 'max_sequence_tokens': 640}
THRESHOLDS = {'extract': 18, 'translate': 18, 'explicit': 18, 'paired': 4}
RECOVER = ('fresh/projection/explicit', 'fresh/batch/explicit')
LINK = re.compile(r'\b(after|once|following|before|until)\b', re.I)


def parent_evidence(reference):
    plan, suite = parent.inputs(reference)
    fit, in_memory = parent.receipts.result(reference, 'fit', plan)
    reload, reloaded = parent.receipts.result(reference, 'reload', plan)
    _, source = parent.receipts.result(reference, 'baseline', plan)
    files = {name: file_hash(reference / 'candidate' / name) for name in parent.ASSETS}
    if fit['weights'] != reload['weights'] or in_memory != reloaded or files != fit['files']:
        raise ValueError('接續的權重或原答不符。')
    extra = reference / 'paraphrases'
    probe_plan = parent.read(extra / 'plan.json')
    probe, probed = (parent.read(extra / f'{name}.json') for name in ('suite', 'candidate-answers'))
    evidence = parent.read(extra / 'candidate-receipt.json')
    if (probe_plan['parent'] != digest(plan) or probe_plan['rows'] != digest(probe)
            or evidence != {'plan': digest(probe_plan), 'answers': digest(probed), 'weights': fit['weights']}
            or len(probe) != len(probed) or len(probe) != 32):
        raise ValueError('舊術語的換問法原答未通過凍結核對。')
    return plan, suite, fit, reloaded, source, probe, probed


def parts(prefix, labels):
    return [{**row, 'id': prefix + row['id']} for row in labels]


def build(reference):
    prior, old, fit, previous, original, probe, probed = parent_evidence(reference)
    selection = prior['selection']
    replay = [row for row in old['train'] if row['state'] in ('withdrawn', 'wrong_scope', 'explicit')]
    train = list(fixtures.rows(fixtures.TRAIN, 'train', selection))
    held = list(fixtures.rows(fixtures.HELD, 'fresh', selection))
    records = {
        'train': train + parts('replay/', replay), 'anchors': old['anchors'],
        'evaluation': held + parts('legacy/', old['evaluation'] + probe),
    }
    parent.trainer.check_split(records)
    if (len(train), len(replay), len(held), len(old['evaluation']), len(probe)) != (64, 36, 72, 80, 32):
        raise ValueError('成對教材與保留組數不符。')
    if {row['term'] for row in train} & ({row['term'] for row in held}
                                        | {row.get('term') for row in old['evaluation']}):
        raise ValueError('新教材包含驗收術語。')
    cached = parts('legacy/', previous + probed)
    # The first experiment's unadapted answers identify concrete earlier regressions.
    base_answers = parts('legacy/', original)
    files = (Path(__file__), Path(fixtures.__file__), Path(parent.__file__))
    plan = {'reference': reference.name, 'parent': digest(prior), 'checkpoint': digest(fit),
            'selection': selection, 'starting_weights': fit['weights'], 'starting_files': fit['files'],
            'suite': digest(records), 'cached': digest(cached), 'original': digest(base_answers),
            'recipe': RECIPE, 'thresholds': THRESHOLDS,
            'sources': {path.name: file_hash(path) for path in files}}
    return plan, records, cached, base_answers


def supervised(tok, row):
    import torch

    prefix = parent.trainer.tokens(tok, row)
    target = tok.encode(row['expected'], add_special_tokens=False) + [tok.eos_token_id]
    if not prefix or len(prefix) + len(target) > RECIPE['max_sequence_tokens']:
        raise ValueError('題目及完整角色指引超過本次序列上限。')
    return torch.tensor([prefix + target[:-1]], device='cuda'), torch.tensor(target, device='cuda')


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, cached, original = build(reference)
    base, _ = learned_models.verify_assets(plan['selection'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    longest = max(len(parent.trainer.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > RECIPE['max_sequence_tokens']:
        raise ValueError(f'教材加原答最多 {longest} 詞元，超過序列上限。')
    folder.mkdir(exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('cached', cached), ('original', original)):
        save(folder / f'{name}.json', value)
    print(len(suite['train']), 'examples', len(suite['evaluation']), 'evaluation', longest, 'max tokens', flush=True)


def inputs(folder):
    saved = parent.read(folder / 'plan.json')
    data = build(local_folder(saved['reference']))
    if any(parent.read(folder / f'{name}.json') != item
           for name, item in zip(('plan', 'suite', 'cached', 'original'), data, strict=True)):
        raise ValueError('凍結的內容與來源摘要有差異。')
    return data


def run(folder, phase):
    configure()
    plan, suite, _, _ = inputs(folder)
    history = {stage: parent.receipts.result(folder, stage, plan)[0] for stage in PHASES[:PHASES.index(phase)]}
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('電腦尚未達到十分鐘閒置。')
    with (folder / f'{phase}.started').open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    result = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    new_folder = folder / 'candidate'
    try:
        if any(importlib.metadata.version(package) != version for package, version in EXPECTED_VERSIONS.items()):
            raise ValueError('本機訓練環境版本不同。')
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
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            path = new_folder if phase == 'reload' else local_folder(plan['reference']) / 'candidate'
            expected = history['fit']['weights'] if phase == 'reload' else plan['starting_weights']
            files = history['fit']['files'] if phase == 'reload' else plan['starting_files']
            if files != {name: file_hash(path / name) for name in parent.ASSETS}:
                raise ValueError('本階段適配器檔案摘要不符。')
            model = PeftModel.from_pretrained(model, path, is_trainable=phase == 'fit', local_files_only=True)
            if adapter_hash(model) != expected:
                raise ValueError('本階段已載入張量摘要不符。')
            input_gate(admitted)
            trainer = parent.trainer
            with (patch.object(trainer, 'RECIPE', RECIPE), patch.object(trainer, 'supervised', supervised)):
                if phase == 'fit':
                    trainer.fit(model, tok, suite, folder, admitted)
                    if adapter_hash(model) == expected or len(parent.read(folder / 'loss.json')) != RECIPE['steps']:
                        raise ValueError('接續更新沒有完成。')
                    result['files'] = {name: file_hash(new_folder / name) for name in parent.ASSETS}
                result['weights'] = adapter_hash(model)
                fresh = [row for row in suite['evaluation'] if row['id'].startswith('fresh/')]
                evaluate = suite['evaluation'] if phase == 'reload' else fresh
                output = trainer.evaluate(model, tok, {'evaluation': evaluate}, folder, phase, admitted)
            input_gate(admitted)
            inputs(folder)
            if phase == 'reload' and digest(output[:len(fresh)]) != history['fit']['answers_sha256']:
                raise ValueError('獨立重載的新題原答不同。')
            result.update(status='complete', answers_sha256=digest(output))
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{phase}.json', result)


def order_is_supported(text, facts, operation):
    earliest, latest = min(match.start() for match in facts), max(match.end() for match in facts)
    action = operation.start()
    for link in LINK.finditer(text):
        start = link.start()
        if any(match.start() <= start < match.end() for match in facts):
            continue
        name = link[0].lower()
        if name in ('after', 'once', 'following') and (action < start < earliest or start < earliest < action):
            return True
        if name == 'before' and (latest <= start < action or start < action < earliest):
            return True
        if name == 'until' and action < start < earliest and re.search(r'\b(?:not|never)\b', text[:start], re.I):
            return True
    return False


def components(case, answer):
    if case['id'].startswith('legacy/'):
        return {'complete': parent.grade(case, answer)}
    try:
        parsed = strict_json(answer)
    except ValueError:
        parsed = None
    if case['mode'] == 'extract':
        valid = isinstance(parsed, dict) and set(parsed) == {'definition', 'action'} and len(answer.splitlines()) == 1
        facts = valid and parsed['definition'] == case['definition']
        action = valid and parsed['action'] == case['action_text']
        return {'format': valid, 'facts': facts, 'action': action, 'complete': facts and action}
    text = parsed.get('translation') if isinstance(parsed, dict) and set(parsed) == {'translation'} else None
    valid = isinstance(text, str) and len(text.splitlines()) == 1
    first, fixed, task = (re.search(case[key], text, re.I) if valid else None for key in ('fact', 'fixed', 'action'))
    facts = bool(first and fixed and not re.search(case['other_fact'], text, re.I))
    action = bool(task and not re.search(case['other_action'], text, re.I))
    order = facts and action and order_is_supported(text, (first, fixed), task)
    return {'format': valid, 'facts': facts, 'action': action, 'order': order, 'complete': order}


def evaluate_one(tok, case, item):
    if (item['id'] != case['id'] or item['input_sha256'] != digest(parent.trainer.tokens(tok, case))
            or not item['generated']):
        raise ValueError('答案原始輸入或題號不同。')
    text = tok.decode(item['generated'], skip_special_tokens=True).strip()
    result = components(case, text)
    scores = result if item['generated'][-1] == tok.eos_token_id else dict.fromkeys(result, False)
    return {'answer': text, 'scores': scores}


def score(folder):
    from transformers import AutoTokenizer

    plan, suite, cached, original = inputs(folder)
    start, raw = parent.receipts.result(folder, 'baseline', plan)
    fit, trained = parent.receipts.result(folder, 'fit', plan)
    reload, final = parent.receipts.result(folder, 'reload', plan)
    if (start['weights'] != plan['starting_weights'] or start['weights'] == fit['weights']
            or fit['weights'] != reload['weights'] or trained != final[:len(trained)]
            or fit['files'] != {name: file_hash(folder / 'candidate' / name) for name in parent.ASSETS}):
        raise ValueError('起點、訓練更新及重載原答無法核對。')
    base, _ = learned_models.verify_assets(plan['selection'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    report = defaultdict(lambda: {'total': 0, 'baseline': 0, 'candidate': 0, 'lost': 0})
    rows, pairs = [], defaultdict(list)
    controls = {item['id']: item for item in original if item['id'].removeprefix('legacy/') in RECOVER}
    recover = {}
    for case, old, new in zip(suite['evaluation'], raw + cached, final, strict=True):
        before, after = (evaluate_one(tok, case, item) for item in (old, new))
        rows.append({'id': case['id'], 'baseline': before, 'candidate': after})
        if case['id'].startswith('legacy/'):
            kind = 'legacy/' + case['group'] + ('/' + case['state'] if 'state' in case else '')
            tags = (kind,)
            if case['id'] in controls:
                unadapted = evaluate_one(tok, case, controls[case['id']])
                if not unadapted['scores']['complete'] or before['scores']['complete']:
                    raise ValueError('舊明文退步的原始分組不同。')
                recover[case['id']] = after['scores']['complete']
        else:
            kind = case['mode']
            tags = (kind,)
            if kind == 'translate':
                pairs[case['scene']].append((before['scores']['complete'], after['scores']['complete']))
        for tag in tags:
            for key, prior in before['scores'].items():
                now = after['scores'][key]
                values = report[tag + '/' + key]
                values['total'] += 1
                values['baseline'] += prior
                values['candidate'] += now
                values['lost'] += prior and not now
    for pair in pairs.values():
        if len(pair) != 4:
            raise ValueError('一個場景需比較兩種限定詞及兩種動作的全部組合。')
        before, after = (all(row[index] for row in pair) for index in range(2))
        values = report['paired/complete']
        values['total'] += 1
        values['baseline'] += before
        values['candidate'] += after
        values['lost'] += before and not after
    gates = {key: report[key + '/complete']['candidate'] >= target for key, target in THRESHOLDS.items()}
    gates['retention'] = all(not row['lost'] for key, row in report.items() if key.startswith('legacy/'))
    gates['restore_two_previous_losses'] = len(recover) == len(RECOVER) and all(recover.values())
    save(folder / 'graded.json', rows)
    save(folder / 'scores.json', {'groups': report, 'gates': gates, 'recover': recover, 'graded': digest(rows)})
    for group, counts in report.items():
        print(group, counts, flush=True)
    print('gates', gates, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('prepare', *PHASES, 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='translation-terms-train-20261125')
    args = cli.parse_args()
    destination = local_folder(args.name)
    if args.phase == 'prepare':
        prepare(destination, local_folder(args.reference))
    elif args.phase == 'score':
        score(destination)
    else:
        run(destination, args.phase)
