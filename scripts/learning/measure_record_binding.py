"""Attribute errors to source lookup, authority order, or full delivery."""
import argparse
from collections import Counter, defaultdict

from assistant import learned_models
from assistant.acceptance import strict_json
from scripts.learning import train_record_binding as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest
from scripts.learning.record_binding_cases import compact


def json_value(answer, ended):
    if ended:
        try:
            return strict_json(answer)
        except ValueError:
            pass
    return None


def measure(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = study.inputs(folder)
    baseline, fresh = study.lora.result(folder, 'baseline', plan)
    checkpoint = study.worker.verified_checkpoint(folder, plan)
    restored, final = study.lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != checkpoint['weights']
            or restored['checkpoint'] != digest(checkpoint)):
        raise ValueError('階段推論的權重有異。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = study.worker.trainer.approvals.prior.tokens
    cached = study.read(folder / 'old-answers.json')
    report = {}
    for arm, answers in (('starting', cached + fresh), ('reloaded', final)):
        triples = defaultdict(dict)
        for case, raw in zip(suite['evaluation'], answers, strict=True):
            if not case['id'].startswith('binding-holdout/'):
                continue
            key, ids = case['id'], raw['generated']
            if not ids or key != raw['id'] or raw['input_sha256'] != digest(tokens(tok, case)):
                raise ValueError('各步原答與凍結輸入不符。')
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            ended = ids[-1] == tok.eos_token_id
            triples[key.rsplit('-', 1)[0]][case['task']] = (case, raw, answer, ended)
        if len(triples) != 16:
            raise ValueError('缺少同一工作情境的三種測量資料。')
        groups = defaultdict(Counter)
        detail = []
        for key, tasks in triples.items():
            lookup, _, found, lookup_ended = tasks['lookup']
            order, raw_order, ordered, order_ended = tasks['order']
            delivery, _, delivery_answer, delivery_ended = tasks['delivery']
            wanted = strict_json(lookup['expected'])
            retrieved = json_value(found, lookup_ended)
            extracted = retrieved == wanted
            ordered_value = json_value(ordered, order_ended)
            wanted_order = strict_json(order['expected'])
            order_correct = ordered_value == wanted_order
            chained = False
            if extracted:
                # Normalize the verified JSON only. Use the model's actual extracted values.
                normalized = compact({name: retrieved[name] for name in wanted})
                mapping_turn = order['messages'][1]
                heading, newline, supplied = mapping_turn['content'].rpartition('\n')
                if not newline or supplied != lookup['expected']:
                    raise ValueError('對照表輸入與抽取測試不是同一份資料。')
                mapped = {**mapping_turn, 'content': heading + newline + normalized}
                exact = {**order, 'messages': [order['messages'][0], mapped, *order['messages'][2:]]}
                if digest(tokens(tok, exact)) != raw_order['input_sha256']:
                    raise ValueError('以實際抽取資料建立的輸入與排序推論不符。')
                chained = order_correct
            delivered = delivery_ended and study.outcome(delivery, delivery_answer)
            counts = {'total': 1, 'lookup_values': extracted, 'lookup_exact': lookup_ended and found == lookup['expected'],
                      'order_values': order_correct, 'order_reversed': len(wanted_order) == 2 and ordered_value == wanted_order[::-1],
                      'chain_tokens_match': extracted, 'lookup_then_order': chained, 'direct_delivery': delivered}
            for group in ('all', lookup['condition']):
                groups[group].update(**counts)
            detail.append({'id': key, **counts})
        report[arm] = {'groups': groups, 'cases': detail}
    save(folder / 'component-scores.json', report)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    for arm, result in measure(local_folder(args.name), args.attempt).items():
        for group, scores in result['groups'].items():
            print(arm, group, dict(scores))
