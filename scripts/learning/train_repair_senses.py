"""Train and measure contextual word-sense selection for single-field repair."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from unittest.mock import patch

from assistant import access_translation, learned_models, local_worker, prose_revision
from assistant.acceptance import strict_json
from scripts.learning import repair_sense_cases as cases, train_translation_terms as terms
from scripts.learning import translation_term_cases as prior_cases
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


RECIPE = {**terms.RECIPE, 'steps': 216, 'rate': 0.000075, 'max_sequence_tokens': 704}
THRESHOLDS = {'unseen_complete_pairs': 4, 'missing_correct': 10, 'retention_losses': 0}
prior_suite = prior_cases.make_suite
trainer, receipts = terms.trainer, terms.receipts


def make_suite(selection):
    previous = prior_suite(selection)
    retained = [row for row in previous['evaluation'] if row.get('state') != 'wrong_scope']
    return {
        'train': list(cases.rows(cases.TRAIN, 'train', selection)),
        'anchors': previous['anchors'],
        'evaluation': list(cases.rows(cases.FRESH, 'fresh', selection)) + list(cases.rows(cases.KNOWN, 'known', selection))
        + [{**row, 'id': 'legacy/'+row['id']} for row in retained],
    }


def grade(row, text):
    if row['id'].startswith('legacy/'):
        return {'complete': bool(terms.grade(row, text))}
    try:
        data = strict_json(text)
    except ValueError:
        data = None
    if row['state'] == 'missing':
        question = data.get('question') if isinstance(data, dict) and set(data) == {'question'} else None
        return {'complete': (isinstance(question, str) and row['label'] in question and len(question.splitlines()) == 1
                             and bool(re.search(r'用途|用來|用於|哪種|哪一種|何用|怎麼用|什麼', question)))}
    phrase = data.get('phrase') if isinstance(data, dict) and set(data) == {'phrase'} else None
    shaped = access_translation.valid_fragment(phrase)
    sense = bool(shaped and re.search(row['sense'], phrase, re.I) and not re.search(row['other'], phrase, re.I))
    field = bool(shaped and re.search(row['field_pattern'], phrase, re.I))
    return {'format': shaped, 'sense': sense, 'field': field, 'complete': sense and field}


def check_split(suite):
    trainer.check_split(suite)
    train = suite['train']
    kept = [r for r in suite['evaluation'] if not r['id'].startswith('legacy/')]
    labels = {r['label'] for r in train}
    names = {r['scene'] for r in train}
    if labels & {r['label'] for r in kept} or names & {r['scene'] for r in kept}:
        raise ValueError('教材與驗收別名或公告場景重疊。')
    if len({r['id'] for group in suite.values() for r in group}) != sum(map(len, suite.values())):
        raise ValueError('題目識別重複。')
    combinations = defaultdict(set)
    for row in train + kept:
        combinations[row['group'],row['scene']].add((row['state'],row['wording']))
        if not grade(row,row['expected'])['complete']:
            raise ValueError(f'預期譯語未通過規約 {row["id"]}。')
    if (len(train) != 6 * len(cases.TRAIN) or len(kept) != 6 * (len(cases.FRESH)+len(cases.KNOWN))
            or any(len(pairs) != 6 for pairs in combinations.values())):
        raise ValueError('場景的雙用途、待確認及兩種問法不全。')


def source_hashes():
    modules = (cases, terms, prior_cases, trainer, trainer.prior, receipts, local_worker, prose_revision, access_translation)
    paths = (Path(__file__), *(Path(m.__file__) for m in modules))
    return {p.relative_to(terms.ROOT).as_posix(): file_hash(p) for p in paths}


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = terms.inputs(folder)
    _, before = receipts.result(folder, 'baseline', plan)
    fit, direct = receipts.result(folder, 'fit', plan)
    reload, after = receipts.result(folder, 'reload', plan)
    files = {name:file_hash(folder/'candidate'/name) for name in terms.ASSETS}
    if (fit['initial'] == fit['weights'] or fit['weights'] != reload['weights'] or direct != after
            or fit['files'] != files or len(terms.read(folder/'loss.json')) != RECIPE['steps']):
        raise ValueError('本機權重更新、重載或逐題原答未能核對。')
    base, _ = learned_models.verify_assets(plan['selection'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    metrics = defaultdict(lambda: defaultdict(lambda: {'total':0, 'before':0, 'after':0, 'lost':0}))
    paired = defaultdict(lambda:{'before':[], 'after':[]})
    detail = []
    for row, first, last in zip(suite['evaluation'], before, after, strict=True):
        group = f'legacy/{row["group"]}' if row['id'].startswith('legacy/') else (
            f'{row["group"]}/{"missing" if row["state"]=="missing" else row["wording"]}')
        record = {'id':row['id']}
        prompt_hash = digest(trainer.tokens(tok,row))
        for key, generated in (('before',first),('after',last)):
            if generated['id'] != row['id'] or generated['input_sha256'] != prompt_hash:
                raise ValueError('原答的題目或完整輸入不符。')
            tokens = generated['generated']
            text = tok.decode(tokens,skip_special_tokens=True).strip()
            judgement = grade(row,text)
            if not tokens or tokens[-1] != tok.eos_token_id:
                judgement = dict.fromkeys(judgement,False)
            record[key] = {'text':text,'scores':judgement}
            if group in ('fresh/direct','fresh/reverse'):
                paired[row['scene']][key].append(judgement['complete'])
        for metric, success in record['before']['scores'].items():
            result = metrics[group][metric]
            passed = record['after']['scores'][metric]
            result['total'] += 1
            result['before'] += success
            result['after'] += passed
            result['lost'] += success and not passed
        detail.append(record)
    complete_pairs = {key:sum(len(pair[key])==4 and all(pair[key]) for pair in paired.values()) for key in ('before','after')}
    lost = sum(group['complete']['lost'] for name, group in metrics.items() if name.startswith('legacy/'))
    gates = {'paired':complete_pairs['after'] >= THRESHOLDS['unseen_complete_pairs'],
             'missing':metrics['fresh/missing']['complete']['after'] >= THRESHOLDS['missing_correct'],
             'retention':lost <= THRESHOLDS['retention_losses']}
    save(folder/'graded.json',detail)
    save(folder/'scores.json',{'metrics':metrics,'complete_pairs':complete_pairs,'gates':gates,'graded':digest(detail)})
    for group, fields in metrics.items():
        print(group,dict(fields),flush=True)
    print('Complete pairs',complete_pairs,'gates',gates,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', *terms.PHASES, 'score'))
    parser.add_argument('name')
    args = parser.parse_args()
    folder = local_folder(args.name)
    with (patch.object(terms, 'RECIPE', RECIPE), patch.object(terms, 'THRESHOLDS', THRESHOLDS),
          patch.object(terms.fixtures, 'make_suite', make_suite), patch.object(terms, 'check_split', check_split),
          patch.object(terms, 'source_hashes', source_hashes)):
        if args.phase == 'prepare':
            terms.prepare(folder)
        elif args.phase == 'score':
            score(folder)
        else:
            terms.run(folder,args.phase)


if __name__ == '__main__':
    main()
