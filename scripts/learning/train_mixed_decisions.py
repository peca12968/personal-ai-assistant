"""Continue the withdrawal adapter while replaying confirmed answers and testing new wording."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import continue_verified_lora as lora, mixed_decision_cases as cases
from scripts.learning import train_withdrawal_replay as previous, review_natural_clarifications as review
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def build(reference):
    prior, old = previous.inputs(reference)
    trained = previous.approvals.read(reference / 'fit.json')
    loaded = previous.approvals.read(reference / 'reload.json')
    outputs = previous.approvals.read(reference / 'reload-answers.json')
    if (trained != loaded or loaded['status'] != 'complete' or loaded['plan_sha256'] != digest(prior)
            or loaded['answers_sha256'] != digest(outputs)):
        raise ValueError('上游候選未通過重載。')
    adapter = reference / 'candidate'
    retained = old['train'][:48] + old['train'][80:128]
    new = [{**row, 'id': 'mixed-train/' + row['id']} for row in cases.cases()]
    withheld = [{**row, 'id': 'fresh-mixed/' + row['id'], 'group': 'fresh-mixed/' + row['group']}
                for row in cases.cases(fresh=True)]
    suite = {'train': retained + new, 'anchors': old['anchors'], 'evaluation': old['evaluation'] + withheld}
    previous.approvals.check_split(suite)
    files = {path.name: file_hash(path) for path in (Path(__file__), Path(cases.__file__), Path(lora.__file__),
                                                    Path(review.__file__), Path(previous.__file__))}
    return suite, {'model': prior['model'], 'reference': reference.name, 'reference_sha256': digest(prior),
                   'starting_adapter': {'path': str(adapter), 'weights': loaded['weights'],
                                        'artifact': file_hash(adapter / 'adapter_model.safetensors'),
                                        'config': file_hash(adapter / 'adapter_config.json')},
                   'trainer': previous.approvals.sources(), 'code': files, 'suite_sha256': digest(suite)}


def inputs(folder):
    plan = previous.approvals.read(folder / 'plan.json')
    suite, expected = build(local_folder(plan['reference']))
    if expected != plan or previous.approvals.read(folder / 'suite.json') != suite:
        raise ValueError('封存資料、來源權重或研究程式變更。')
    return plan, suite


def prepare(folder, reference):
    suite, plan = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)


def check_answers(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    summaries = {}
    initial = set()
    for stage in ('baseline', 'reload'):
        receipt, rows = lora.result(folder, stage, plan)
        if stage == 'baseline' and receipt['weights'] != plan['starting_adapter']['weights']:
            raise ValueError('基線權重與上輪候選不符。')
        if stage == 'reload':
            fit, _ = lora.result(folder, 'fit', plan)
            if fit != receipt or receipt['weights'] == plan['starting_adapter']['weights']:
                raise ValueError('本輪訓練或完整重載未驗證。')
        counts = defaultdict(Counter)
        judged = []
        for case, raw in zip(suite['evaluation'], rows, strict=True):
            ids = raw['generated']
            if (not ids or raw['id'] != case['id']
                    or raw['input_sha256'] != digest(previous.approvals.prior.tokens(tokenizer, case))):
                raise ValueError('驗收原答與題目不符。')
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            asks = '?' in answer or '？' in answer
            if case['needs_question']:
                exact = previous.benchmark.question_matches(case, answer) or review.alternatives_question(case, answer)
            else:
                exact = answer == case['expected']
            ok = ids[-1] == tokenizer.eos_token_id and exact
            split = case['id'].split('/', 1)[0]
            if ok and stage == 'baseline':
                initial.add(case['id'])
            group = split + ('/asks' if case['needs_question'] else '/answers')
            for key in (group, case['group']):
                counts[key].update(total=1, correct=ok, lost=case['id'] in initial and not ok,
                                   extra_question=asks and not case['needs_question'])
            judged.append({'id': case['id'], 'exact': ok, 'raw': answer})
        summaries[stage] = counts
        save(folder / f'{stage}-graded.json', judged)
    save(folder / 'scores.json', summaries)
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score', *lora.STAGES))
    parser.add_argument('name')
    parser.add_argument('--reference')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.reference:
            parser.error('prepare requires --reference.')
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        print(json.dumps(check_answers(folder), ensure_ascii=False))
    else:
        lora.run(folder, args.stage, inputs)
