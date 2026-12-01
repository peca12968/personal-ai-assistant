"""Train value, source citation and clarification on matched natural dialogues."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import clarification_training_cases as tasks, evaluate_natural_decisions as benchmark
from scripts.learning import train_approval_corrections as approvals
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def _test_case(row):
    if row['needs_question']:
        expected = f'請確認「{row["selected"]}」這次的{row["field"]}要填什麼？'
    else:
        expected = row['source'] if row['mode'] == 'source' else row['answer']
    return {**row, 'id': 'earlier/' + row['id'], 'group': 'earlier/' + row['mode'] + '/' + row['state'],
            'expected': expected}


def sources():
    return {path.name: file_hash(path) for path in (Path(__file__), Path(tasks.__file__), Path(benchmark.__file__))}


def prepare(folder, earlier):
    plan, probes = benchmark.inputs(earlier)
    previous = local_folder(plan['reference'])
    comparison = approvals.read(previous / 'comparison.json')
    _, prior = approvals.inputs(local_folder(comparison['reference']))
    common = prior['train'][:64]
    fresh = [{**row, 'id': 'fresh/' + row['id'], 'group': 'fresh/' + row['group']}
             for row in tasks.cases(holdout=True)]
    suite = {'train': common + tasks.cases(), 'anchors': prior['anchors'],
             'evaluation': [_test_case(row) for row in probes] + fresh}
    approvals.check_split(suite)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'suite.json', suite)
    save(folder / 'plan.json', {'model': plan['base'], 'suite_sha256': digest(suite), 'previous_sha256': digest(plan),
                               'source_files': approvals.sources(), 'recipe': approvals.RECIPE})
    save(folder / 'study.json', {'sources': sources(), 'reference': earlier.name, 'plan': digest(plan)})


def verify(folder):
    source = approvals.read(folder / 'study.json')
    if source['sources'] != sources():
        raise ValueError('自然澄清的題目或執行程式有變動。')
    ref, _ = benchmark.inputs(local_folder(source['reference']))
    frozen, suite = approvals.inputs(folder)
    if source['plan'] != digest(ref) or frozen['previous_sha256'] != digest(ref) or frozen['model'] != ref['base']:
        raise ValueError('參照來源或初始權重不符。')
    return frozen, suite


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = verify(folder)
    approvals.score(folder)
    root, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    scores, details = {}, {}
    for phase in ('baseline', 'reload'):
        counts = defaultdict(Counter)
        assessment = []
        rows = approvals.read(folder / f'{phase}-answers.json')
        for case, row in zip(suite['evaluation'], rows, strict=True):
            if case['id'] != row['id']:
                raise ValueError('原答與題目不符。')
            ids = row['generated']
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            expected = benchmark.question_matches(case, text) if case['needs_question'] else text == case['expected']
            valid = ids[-1] == tokenizer.eos_token_id and expected
            asks = '?' in text or '？' in text
            counts[case['group']].update(total=1, correct=valid, asks=asks)
            assessment.append({'id': row['id'], 'response': text, 'valid': valid, 'asks': asks})
        scores[phase], details[phase] = counts, assessment
    old_correct = {row['id'] for row in details['baseline'] if row['valid']}
    for case, row in zip(suite['evaluation'], details['reload'], strict=True):
        scores['reload'][case['group']]['losses'] += row['id'] in old_correct and not row['valid']
    save(folder / 'scores.json', scores)
    for phase, report in details.items():
        save(folder / f'{phase}-graded.json', report)
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','score', *approvals.STAGES))
    parser.add_argument('name')
    parser.add_argument('--earlier')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.earlier:
            parser.error('prepare requires --earlier.')
        prepare(folder, local_folder(args.earlier))
    elif args.stage == 'score':
        print(json.dumps(score(folder), ensure_ascii=False))
    else:
        verify(folder)
        approvals.run(folder, args.stage)
        verify(folder)
