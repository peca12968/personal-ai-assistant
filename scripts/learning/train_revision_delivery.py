"""Fit real local weights for changed item selections and complete literal deliveries."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import continue_verified_lora as lora, revision_delivery_cases as cases
from scripts.learning import train_approval_corrections as approvals, train_selected_scope as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def build(reference):
    old_plan, old_suite = prior.inputs(reference)
    fit, responses = lora.result(reference, 'fit', old_plan)
    reloaded, again = lora.result(reference, 'reload', old_plan)
    if fit != reloaded or responses != again:
        raise ValueError('來源模型未通過完整的重載核對。')
    held = [(case, raw) for case, raw in zip(old_suite['evaluation'], responses, strict=True)
            if case['group'] in ('general', 'earlier/fresh-retention/personal', 'mixed-ask', 'mixed-answer')
            or case['id'].startswith('selected-holdout/')]
    if len(held) != 168 or any(case['id'] != reply['id'] for case, reply in held):
        raise ValueError('保留題與原始回答無法對照。')
    replay = [row for row in old_suite['train'] if row['id'].startswith('selected-train/')]
    replay.extend(row for row in old_suite['train'] if row['id'].startswith('replay-mixed/')
                  and row['group'] in ('other-agreed', 'withdrawn', 'adopted'))
    train = [{**row, 'id': 'revision-train/' + row['id']} for row in cases.cases()]
    test = [{**row, 'id': 'delivery-holdout/' + row['id'], 'group': 'new/delivery-' + row['group']}
            for row in cases.cases(fresh=True)]
    suite = {'train': train + replay, 'anchors': old_suite['anchors'],
             'evaluation': [case for case, _ in held] + test}
    approvals.check_split(suite)
    cached = [raw for _, raw in held]
    adapter = reference / 'candidate'
    plan = {'reference': reference.name, 'prior_plan': digest(old_plan), 'prior_reload': digest(reloaded),
            'model': old_plan['model'], 'starting_adapter': {'path': str(adapter), 'weights': reloaded['weights'],
                'files': {name: file_hash(adapter / name) for name in
                          ('adapter_model.safetensors', 'adapter_config.json')}},
            'suite': digest(suite), 'cached': digest(cached), 'trainer': approvals.sources(),
            'files': {p.name: file_hash(p) for p in
                      (Path(__file__), Path(cases.__file__), Path(prior.__file__), Path(lora.__file__))}}
    return plan, suite, cached


def inputs(folder):
    saved = approvals.read(folder / 'plan.json')
    plan, suite, cached = build(local_folder(saved['reference']))
    if (plan != saved or suite != approvals.read(folder / 'suite.json')
            or cached != approvals.read(folder / 'old-answers.json')):
        raise ValueError('計畫、來源權重或實際驗收輸入變更。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation']
                                         if row['id'].startswith('delivery-holdout/')]}


def prepare(folder, reference):
    plan, suite, cached = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    save(folder / 'old-answers.json', cached)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    original, fresh = lora.result(folder, 'baseline', plan)
    fit, immediate = lora.result(folder, 'fit', plan)
    restored, output = lora.result(folder, 'reload', plan)
    if (original['weights'] != plan['starting_adapter']['weights'] or fit != restored or immediate != output
            or original['weights'] == restored['weights']):
        raise ValueError('起始、訓練和重載的權重或生成資料不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    cached = approvals.read(folder / 'old-answers.json')
    baseline = set()
    scores = {}
    for phase, rows in (('baseline', cached + fresh), ('reloaded', output)):
        counts, pairs, inspected = defaultdict(Counter), defaultdict(list), []
        for case, raw in zip(suite['evaluation'], rows, strict=True):
            ids, key = raw['generated'], case['id']
            if raw['id'] != key or not ids or raw['input_sha256'] != digest(approvals.prior.tokens(tok, case)):
                raise ValueError('模型原答與凍結輸入無法逐題對照。')
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            ok = ids[-1] == tok.eos_token_id and prior.prior.outcome(case, answer)
            if phase == 'baseline' and ok:
                baseline.add(key)
            groups = {case['group']}
            if key.startswith('delivery-holdout/'):
                groups.update(('new/ask' if case['needs_question'] else 'new/answer', 'new/' + case['form']))
                pairs[key.rsplit('-', 1)[0]].append(ok)
            if key.startswith('fresh-mixed/'):
                groups.add('old/' + key.rsplit('-', 1)[-1])
            for group in groups:
                counts[group].update(total=1, correct=ok, lost=key in baseline and not ok)
            inspected.append({'id':key, 'answer':answer, 'correct':ok})
        if len(pairs) != 24 or any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError('單欄與 JSON 配對不完整。')
        counts['new/both'] = dict(total=24, correct=sum(map(all, pairs.values())))
        scores[phase] = dict(counts)
        save(folder / f'{phase}-graded.json', inspected)
    save(folder / 'scores.json', scores)
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *lora.STAGES, 'score'))
    parser.add_argument('name')
    parser.add_argument('--reference', default='selected-scope-20261124')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        reports = score(folder)
        for group, final in reports['reloaded'].items():
            print(group, reports['baseline'][group]['correct'], final)
    else:
        lora.run(folder, args.stage, fresh_inputs if args.stage == 'baseline' else inputs)
