"""Rehearse proven decisions while learning matched alternative phrasings."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import continue_verified_lora as lora, paraphrased_decision_cases as cases
from scripts.learning import train_withdrawal_replay as parent, review_natural_clarifications as review
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def build(reference):
    ready, prior = parent.inputs(reference)
    fit, _ = lora.result(reference, 'fit', ready)
    restored, _ = lora.result(reference, 'reload', ready)
    if fit != restored:
        raise ValueError('來源權重未交付完整的重載證據。')
    weights = reference / 'candidate'
    replay = prior['train'][:48]
    replay += [row for row in prior['train'][80:] if row['needs_question']][:24]
    replay += [row for row in prior['train'][80:] if not row['needs_question']][:24]
    paired_training = [{**row, 'id': 'paired-train/' + row['id']} for row in cases.cases()]
    paired_testing = [{**row, 'id': 'new-pair/' + row['id'], 'group': 'new-pair/' + row['group']}
                      for row in cases.cases(fresh=True)]
    suite = {'train': replay + paired_training, 'anchors': prior['anchors'],
             'evaluation': prior['evaluation'] + paired_testing}
    parent.approvals.check_split(suite)
    artifacts = (Path(__file__), Path(cases.__file__), Path(lora.__file__), Path(review.__file__))
    return suite, {'model': ready['model'], 'reference': reference.name, 'reference_sha256': digest(ready),
                   'starting_adapter': {'path': str(weights), 'weights': restored['weights'],
                                        'tensor_sha256': file_hash(weights / 'adapter_model.safetensors'),
                                        'config_sha256': file_hash(weights / 'adapter_config.json')},
                   'trainer': parent.approvals.sources(), 'code': {f.name: file_hash(f) for f in artifacts},
                   'suite_sha256': digest(suite)}


def inputs(folder):
    saved = parent.approvals.read(folder / 'plan.json')
    suite, plan = build(local_folder(saved['reference']))
    if saved != plan or suite != parent.approvals.read(folder / 'suite.json'):
        raise ValueError('凍結題目、訓練程式或來源權重變更。')
    return plan, suite


def prepare(folder, reference):
    suite, plan = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    fit, _ = lora.result(folder, 'fit', plan)
    prior_correct, scores = set(), {}
    for phase in ('baseline', 'reload'):
        receipt, rows = lora.result(folder, phase, plan)
        if phase == 'baseline' and receipt['weights'] != plan['starting_adapter']['weights']:
            raise ValueError('起始權重不符。')
        if phase == 'reload' and (receipt != fit or receipt['weights'] == plan['starting_adapter']['weights']):
            raise ValueError('無法確認權重變動與完整重載。')
        counts = defaultdict(Counter)
        pairs = defaultdict(list)
        log = []
        for item, row in zip(suite['evaluation'], rows, strict=True):
            ids = row['generated']
            if (item['id'] != row['id'] or not ids
                    or row['input_sha256'] != digest(parent.approvals.prior.tokens(tokenizer, item))):
                raise ValueError('原答的實際輸入與驗收題目不符。')
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            ask = item['needs_question']
            matched = (parent.benchmark.question_matches(item, answer) or review.alternatives_question(item, answer)
                       if ask else answer == item['expected'])
            ok = ids[-1] == tokenizer.eos_token_id and matched
            key = item['id']
            if phase == 'baseline' and ok:
                prior_correct.add(key)
            extra = not ask and ('?' in answer or '？' in answer)
            scope = key.split('/', 1)[0]
            groups = [item['group'], scope + ('/needs-question' if ask else '/can-answer')]
            for group in groups:
                counts[group].update(total=1, correct=ok, lost=key in prior_correct and not ok, extra_question=extra)
            if scope == 'new-pair':
                pairs[key.rsplit('-', 1)[0]].append(ok)
            log.append({'id': key, 'correct': ok, 'raw': answer})
        assert all(len(pair) == 2 for pair in pairs.values())
        counts['both-phrasings'] = dict(total=len(pairs), correct=sum(all(pair) for pair in pairs.values()))
        scores[phase] = counts
        save(folder / f'{phase}-graded.json', log)
    save(folder / 'scores.json', scores)
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','score', *lora.STAGES))
    parser.add_argument('name')
    parser.add_argument('--reference')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.reference:
            parser.error('prepare requires --reference.')
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        print(json.dumps(score(folder), ensure_ascii=False))
    else:
        lora.run(folder,args.stage,inputs)
