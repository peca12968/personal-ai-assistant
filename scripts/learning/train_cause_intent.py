"""Train a local adapter to distinguish three scopes of withdrawal."""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from assistant.acceptance import strict_json
from scripts.learning import cause_intent_cases as cases, continue_verified_lora as worker
from scripts.learning import train_form_corrections as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


REFERENCE = 'form-corrections-20261124'
RECIPE = {**worker.approvals.RECIPE, 'steps': 144, 'rate': 0.00009}
GENERATION = {**prior.RECIPE, 'max_new_tokens': 96}
ASSETS = ('adapter_config.json', 'adapter_model.safetensors')
read, evaluate = worker.approvals.read, prior.evaluate


def check_split(suite):
    worker.approvals.check_split(suite)
    scenes = {}
    for split in ('train', 'evaluation'):
        sets = defaultdict(dict)
        for row in suite[split]:
            if row['id'].startswith('cause-intent/'):
                sets[row['scene']][row['action']] = row['messages'][:-1]
        if (not sets or any(set(items) != set(cases.OPERATIONS)
                            or any(value != items['ask'] for value in items.values()) for items in sets.values())):
            raise ValueError('撤回對照必須共用完整前文並涵蓋四種結果。')
        scenes[split] = set(sets)
    if scenes['train'] & scenes['evaluation']:
        raise ValueError('撤回意圖的驗收場景在教材出現。')


def build():
    source = local_folder(REFERENCE)
    previous, old = prior.inputs(source)
    receipt, answers = worker.result(source, 'baseline', previous)
    selection = previous['source']
    _, adapter = learned_models.verify_assets(selection)
    if adapter is None or len(answers) != len(old['evaluation']):
        raise ValueError('無法核對已訓練的個人模型及起點。')
    anchors = [{**row, 'id': row['id'].replace('personal-', 'personal/', 1)} for row in old['anchors']]
    retained = [row for row in old['evaluation'] if row['group'] == 'retention']
    retained += [row for row in old['evaluation'] if row['group'] == 'fresh'][::8]
    suite = {'train': list(cases.cases()), 'anchors': anchors,
             'evaluation': list(cases.cases(held=True)) + retained}
    check_split(suite)
    paths = (Path(__file__), *(Path(module.__file__) for module in (cases, worker, worker.approvals, prior)))
    plan = {'model': selection, 'suite': digest(suite), 'recipe': RECIPE, 'generation': GENERATION,
            'starting_adapter': {'path': str(adapter), 'weights': receipt['weights'],
                                 'files': {name: file_hash(adapter / name) for name in ASSETS}},
            'receipt': digest(receipt), 'sources': {path.name: file_hash(path) for path in paths}}
    return plan, suite


def inputs(folder):
    plan, suite = build()
    if plan != read(folder / 'plan.json') or suite != read(folder / 'suite.json'):
        raise ValueError('本機撤回意圖的教材、保留題或權重來源變動。')
    return plan, suite


def prepare(folder):
    from transformers import AutoTokenizer

    plan, suite = build()
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    longest = max(len(prior.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > 512:
        raise ValueError(f'凍結題目連答案最長為 {longest} 詞元。')
    folder.mkdir()
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    print({key: len(rows) for key, rows in suite.items()}, 'max tokens', longest, flush=True)


def grade(case, output):
    if case['group'] != 'new':
        return {'complete': output == case['expected']}
    try:
        actual = strict_json(output)
    except ValueError:
        actual = None
    expected = strict_json(case['expected'])
    proper = isinstance(actual, dict) and actual.keys() == expected.keys()
    action = bool(proper and actual['action'] == expected['action'])
    field = bool(proper and all(actual[key] == expected[key] for key in ('subject', 'field')))
    source = bool(proper and actual['ref'] == expected['ref'])
    return {'action': action, 'field': field, 'source': source, 'complete': action and field and source}


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    records = {stage: worker.result(folder, stage, plan) for stage in worker.STAGES}
    start = records['baseline'][0]['weights']
    fit, saved = records['fit']
    loaded, replay = records['reload']
    assets = {name: file_hash(folder / 'candidate' / name) for name in ASSETS}
    if (start != plan['starting_adapter']['weights'] or start == fit['weights']
            or fit['weights'] != loaded['weights'] or replay != saved
            or read(folder / 'candidate-files.json') != assets or len(read(folder / 'loss.json')) != RECIPE['steps']):
        raise ValueError('參數更新、獨立重載或原答核對未通過。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    report, by_scene, details = defaultdict(dict), defaultdict(list), []
    for case, first, last in zip(suite['evaluation'], records['baseline'][1], replay, strict=True):
        entry = {'id': case['id']}
        original = digest(prior.tokens(tok, case))
        for stage, answer in (('before', first), ('after', last)):
            ids = answer['generated']
            if answer['id'] != case['id'] or answer['input_sha256'] != original or not ids:
                raise ValueError('驗收原答與凍結輸入不符。')
            text = tok.decode(ids, skip_special_tokens=True).strip()
            results = grade(case, text)
            if ids[-1] != tok.eos_token_id:
                results = dict.fromkeys(results, False)
            entry[stage] = {'text': text, 'results': results}
        before, after = (entry[stage]['results'] for stage in ('before', 'after'))
        if case['group'] == 'new':
            groups = ('new', 'new/' + case['action'])
            by_scene[case['scene']].append((before['complete'], after['complete']))
        else:
            groups = ('retained', 'retained/' + ('profile' if '/profile/' in case['id'] else case['group']))
        for key in groups:
            for metric, earlier in before.items():
                counts = report[key].setdefault(metric, {'total': 0, 'before': 0, 'after': 0, 'lost': 0})
                counts['total'] += 1
                counts['before'] += earlier
                counts['after'] += after[metric]
                counts['lost'] += earlier and not after[metric]
        details.append(entry)
    paired = {stage: sum(all(pair[index] for pair in group) for group in by_scene.values())
              for index, stage in enumerate(('before', 'after'))}
    paired['total'] = len(by_scene)
    check = report['new']['complete']
    gates = {'new': check['after'] > check['before'] and not check['lost'],
             'paired': paired['after'] > paired['before'],
             'retention': report['retained']['complete']['lost'] == 0}
    save(folder / 'graded.json', details)
    save(folder / 'scores.json', {'groups': report, 'paired': paired, 'gates': gates})
    for group, counts in report.items():
        print(group, counts, flush=True)
    print('paired', paired, 'gates', gates, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *worker.STAGES, 'score'))
    parser.add_argument('name')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder)
    elif args.stage == 'score':
        score(folder)
    else:
        if args.stage == 'reload' and read(folder / 'candidate-files.json') != {
                name: file_hash(folder / 'candidate' / name) for name in ASSETS}:
            raise ValueError('候選適配器檔案自保存後變動。')
        def generate(*args):
            with patch.object(prior, 'RECIPE', GENERATION):
                return evaluate(*args)

        with (patch.object(worker.approvals, 'RECIPE', RECIPE), patch.object(prior, 'evaluate', generate)):
            worker.run(folder, args.stage, inputs)
        if args.stage == 'fit':
            save(folder / 'candidate-files.json', {name: file_hash(folder / 'candidate' / name) for name in ASSETS})


if __name__ == '__main__':
    main()
