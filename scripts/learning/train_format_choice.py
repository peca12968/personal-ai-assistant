"""Train matched format and authority examples and check retained skills."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import conflict_retention_cases, format_choice_pairs
from scripts.learning import measure_format_change, measure_format_resume, train_record_retention_balance as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
FRESH = 'format-choice-holdout/'
REPLAY_COUNT = 96
RATE = 0.000035
PROBES = (
    ('format-resume-20261125', measure_format_resume),
    ('format-change-20261125', measure_format_change),
)


def previous_probe(name, source, parent):
    folder = local_folder(name)
    plan = read(folder / 'plan.json')
    suite = source.holdout()
    receipt, answers = lora.result(folder, 'baseline', plan)
    if (plan['source'] != file_hash(Path(source.__file__)) or plan['model'] != parent['model']
            or plan['starting_adapter'] != parent['starting_adapter']
            or receipt['weights'] != parent['starting_adapter']['weights']
            or plan['suite'] != digest(suite) or read(folder / 'suite.json') != suite
            or len(answers) != len(suite['evaluation'])):
        raise ValueError('既有格式驗收權重、題目或原答不符。')
    return suite['evaluation'], answers, digest(receipt)


def build(reference):
    parent, earlier = prior.inputs(reference)
    reference_receipt, baseline = lora.result(reference, 'baseline', parent)
    if (reference_receipt['weights'] != parent['starting_adapter']['weights']
            or len(baseline) != len(earlier['evaluation'])):
        raise ValueError('共同題的原答與起始權重不符。')
    training = format_choice_pairs.cases()
    replay = [row for row in earlier['train'] if row['id'].startswith(('record-format-train/', 'scoped-choice-train/'))]
    replay += [{**row, 'id': 'retention-train/' + row['id']} for row in conflict_retention_cases.cases()
               if row['state'] in ('other', 'draft', 'withdrawn')]
    if len(training) != REPLAY_COUNT or len(replay) != REPLAY_COUNT:
        raise ValueError('訓練教材與保留練習各需 96 例。')
    evaluation = list(earlier['evaluation'])
    receipts = [digest(reference_receipt)]
    for name, source in PROBES:
        cases, answers, proof = previous_probe(name, source, parent)
        evaluation.extend(cases)
        baseline.extend(answers)
        receipts.append(proof)
    suite = {'train': training + replay, 'anchors': earlier['anchors'],
             'evaluation': evaluation + format_choice_pairs.cases(held=True)}
    worker.trainer.approvals.check_split(suite)
    plan = {key: parent[key] for key in ('model', 'personal_teacher', 'starting_adapter', 'trainer')}
    plan.update(reference=reference.name, recipe={**parent['recipe'], 'rate': RATE}, suite=digest(suite),
                baseline_sources=receipts, cached_answers=digest(baseline), sources={
                    path.name: file_hash(path) for path in (
                        Path(__file__), Path(format_choice_pairs.__file__), Path(worker.__file__),
                        Path(worker.trainer.__file__), Path(conflict_retention_cases.__file__),
                    )
                })
    return plan, suite, baseline


def inputs(folder):
    saved = read(folder / 'plan.json')
    plan, suite, baseline = build(local_folder(saved['reference']))
    if (plan != saved or suite != read(folder / 'suite.json') or baseline != read(folder / 'cached-answers.json')):
        raise ValueError('凍結的資料、規約或比較原答已變更。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith(FRESH)]}


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, baseline = build(reference)
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    evaluator = worker.trainer.approvals.prior
    bounded = [len(evaluator.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
               for row in suite['train'] + suite['anchors']]
    if max(bounded) > 512:
        raise ValueError(f'教材加原答最長 {max(bounded)} 個詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('cached-answers', baseline)):
        save(folder / f'{name}.json', value)
    print(f"{len(suite['train'])} updates, {len(suite['evaluation'])} held cases, max training tokens {max(bounded)}", flush=True)


def fit(folder):
    original = worker.trainer.fit

    def configured(model, tokenizer, suite, dest, admitted, plan):
        with patch.object(worker.trainer, 'RECIPE', plan['recipe']):
            original(model, tokenizer, suite, dest, admitted, plan)

    with patch.object(worker.trainer, 'fit', configured):
        worker.run(folder, 'fit', inputs)


def labels(case):
    prefix = case['id'].split('/', 1)[0]
    if prefix in ('format-change', 'format-resume', 'format-choice-holdout'):
        stage, form = case['stage'], case['form']
        groups = [prefix, f'{prefix}/{stage}/{form}']
        if 'mode' in case:
            groups.append(f"{prefix}/{case['mode']}/{stage}")
        if 'variant' in case:
            groups.append(f"{prefix}/{case['variant']}")
            authority = 'effective' if case['active'] else 'approved'
            groups.append(f'{prefix}/{authority}/{form}')
        return groups
    return prior.labels(case)


def evaluate_rows(cases, rows, fingerprints, tokenizer):
    for case, raw, signature in zip(cases, rows, fingerprints, strict=True):
        ids = raw['generated']
        if not ids or raw['id'] != case['id'] or raw['input_sha256'] != signature:
            raise ValueError('答案與凍結實際輸入不符。')
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        measured = case['id'].startswith((FRESH, 'format-resume/', 'format-change/', 'resume-holdout/'))
        correct = text == case['expected'] if measured else prior.previous.outcome(case, text)
        yield text, ids[-1] == tokenizer.eos_token_id and correct


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    control, fresh = lora.result(folder, 'baseline', plan)
    marker = worker.verified_checkpoint(folder, plan)
    restored, current = lora.result(folder, f'reload-{attempt}', plan)
    if (control['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != marker['weights']
            or restored['checkpoint'] != digest(marker)):
        raise ValueError('評分的權重與保存或重載證據不符。')
    baseline = read(folder / 'cached-answers.json') + fresh
    cases = suite['evaluation']
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    fingerprints = [digest(tokens(tok, case)) for case in cases]
    before = evaluate_rows(cases, baseline, fingerprints, tok)
    after = evaluate_rows(cases, current, fingerprints, tok)
    groups, detail = defaultdict(Counter), []
    changed, matched = {'gained': [], 'lost': []}, defaultdict(list)
    for case, (old_text, old), (new_text, new) in zip(cases, before, after, strict=True):
        gained, lost = new and not old, old and not new
        if gained or lost:
            changed['gained' if gained else 'lost'].append(case['id'])
        for label in labels(case):
            groups[label].update(total=1, old=old, new=new, gained=gained, lost=lost)
        if case['id'].startswith('format-change/'):
            matched['prior/' + case['pair']].append((old, new))
        if case['id'].startswith(FRESH):
            matched[f"fresh/{case['workflow']}/{case['original']}/{case['stage']}"].append((old, new))
        detail.append({'id': case['id'], 'old': old_text, 'new': new_text, 'old_correct': old, 'new_correct': new})
    paired = defaultdict(Counter)
    for key, outcomes in matched.items():
        if len(outcomes) != 2:
            raise ValueError('格式驗收配對不完整。')
        paired[key.split('/', 1)[0]].update(total=1, old=all(x[0] for x in outcomes), new=all(x[1] for x in outcomes))
    save(folder / 'scores.json', {'groups': groups, 'pairs': paired, 'changes': changed})
    save(folder / 'graded.json', detail)
    for name in ('previous-suite', 'earlier/fresh-retention/personal', 'new/retention-other',
                 'format-resume', 'format-change', 'format-choice-holdout'):
        print(name, dict(groups[name]), flush=True)
    print('both correct', {key: dict(value) for key, value in paired.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-retention-lower-rate-20261124')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'fit':
        fit(folder)
    elif args.stage == 'reload':
        worker.run(folder, 'reload', inputs, attempt=args.attempt)
    else:
        score(folder, args.attempt)
