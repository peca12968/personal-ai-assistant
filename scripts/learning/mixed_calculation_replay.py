"""Replay a synthetic evaluation of official updates and one-time calculations."""

import argparse
import json
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from assistant import document_calculation
from assistant.acceptance import strict_json
from assistant.backup import create_backup, restore_backup
from assistant.decision_table import _SCENARIO_START
from assistant.goal_guidance_sources import standalone_clauses
from assistant.store import Store
from scripts.daily_expenses import DailyAssistant


FORMAL, TRIAL = '正式更正', '一次試算'
_NUMERIC = r'-?[0-9]{1,18}(?:\.[0-9]{1,8})?'
_CONFIRMATION = re.compile(r'正式(?:改|更正|紀錄|確認|核定)|實際確定')
_DISAVOWAL = re.compile(r'未(?:採用|核准|同意)|無關|未定|不採用|並未|會議提議')


def parse_response(raw):
    fence = re.fullmatch(r'\x60{3}json[ \t]*\r?\n([\s\S]+?)\r?\n\x60{3}', raw.strip(), re.I)
    payload = fence[1] if fence else raw
    return strict_json(payload, parse_float=Decimal), fence is not None


def _number(value, unit):
    if type(value) not in (str, int, Decimal):
        raise ValueError('數值格式不符。')
    match = re.fullmatch(rf'({_NUMERIC})(?:\s*{re.escape(unit)})?', str(value).strip())
    if match is None:
        raise ValueError('數值或單位不符。')
    return match[1]


def _field_pair(parsed, role, case):
    pair = parsed[role]
    if isinstance(pair, list) and len(pair) == 1 and isinstance(pair[0], list):
        pair = pair[0]
    if not isinstance(pair, list) or len(pair) != 2 or pair[0] not in case['fields']:
        raise ValueError('欄位不符。')
    return pair[0], _number(pair[1], case['unit'])


def _bound_quote(note, quote, field, number, unit, item, *, trial):
    if not isinstance(quote, str) or not quote or note.count(quote) != 1:
        raise ValueError('原話無法唯一定位。')
    start = note.index(quote)
    literal = quote.rstrip('。；！')
    clause = next((text for offset, text, question in standalone_clauses(note)
                   if not question and offset <= start and start + len(literal) <= offset + len(text)), None)
    if not clause or field not in literal or _DISAVOWAL.search(clause):
        raise ValueError('原話沒有對應的有效欄位。')
    if _SCENARIO_START.match(clause):
        if not trial:
            raise ValueError('正式欄位引用了假設。')
    elif trial or item not in clause or not _CONFIRMATION.search(clause):
        raise ValueError('原話的範圍無法核對。')
    if not re.search(rf'(?<![0-9.\-]){re.escape(number)}\s*{re.escape(unit)}', literal):
        raise ValueError('原話缺少同單位的完整數值。')
    return {'start': start, 'end': start + len(quote), 'quote': quote}


def expand_indexed(selection, case):
    if not isinstance(selection, dict) or selection.keys() != {FORMAL, TRIAL}:
        raise ValueError('模型未回傳兩種原句編號。')
    clauses = standalone_clauses(case['note'])
    expanded = {}
    for role, proof in ((FORMAL, '正式依據'), (TRIAL, '試算依據')):
        choice = selection[role]
        if type(choice) is not int or not 1 <= choice <= len(clauses):
            raise ValueError('模型選了無法核對的原句編號。')
        _, quote, question = clauses[choice - 1]
        labels = [field for field in case['fields'] if field in quote]
        numbers = re.findall(rf'(?<![0-9.\-])({_NUMERIC})\s*{re.escape(case["unit"])}', quote)
        if question or len(labels) != 1 or len(numbers) != 1:
            raise ValueError('選中的原句沒有唯一欄位及數值。')
        expanded[role] = [labels[0], numbers[0]]
        expanded[proof] = quote
    return expanded


def check(candidate, case):
    if set(candidate) != {FORMAL, TRIAL, '正式依據', '試算依據'}:
        raise ValueError('原答欄位無法核對。')
    formal = _field_pair(candidate, FORMAL, case)
    trial = _field_pair(candidate, TRIAL, case)
    left = _bound_quote(case['note'], candidate['正式依據'], *formal, case['unit'], case['item'], trial=False)
    right = _bound_quote(case['note'], candidate['試算依據'], *trial, case['unit'], case['item'], trial=True)
    if left['start'] < right['end'] and right['start'] < left['end']:
        raise ValueError('正式更正及一次試算的引文重疊。')
    return formal, trial, (left, right)


class _NoModel:
    def answer(self, *args, **kwargs):
        raise AssertionError('精確試算不得呼叫模型。')


def replay(case, formal, trial, directory):
    directory.mkdir()
    store = Store(directory / 'assistant.sqlite3')
    sid = store.new_session(case['item'])
    app = DailyAssistant(store, _NoModel())
    fields = case['fields']
    unit = case['unit']
    op = {'sum': '加上', 'difference': '減去'}[case['op']]

    def attach(label, value, name):
        return store.import_document_bytes(sid, name, f'{label}：{value} {unit}。'.encode('utf8'))['id']

    def formula(refs):
        return (f'文件問答：計算 [D{refs[0]}:L1] 的{fields[0]} {op} [D{refs[1]}:L1] 的{fields[1]}，'
                f'單位為 {unit}。')

    original_refs = [attach(field, value, f'原值{n}.txt')
                     for n, (field, value) in enumerate(zip(fields, case['base'], strict=True), 1)]
    original = app.ask(sid, formula(original_refs))
    source_id = store.add_message(sid, 'user', case['note'])
    actual_refs = original_refs.copy()
    actual_refs[fields.index(formal[0])] = attach(*formal, '正式欄位.txt')
    actual = app.ask(sid, formula(actual_refs))
    target = actual_refs[fields.index(trial[0])]
    conditional = app.ask(sid, formula(actual_refs) + f'假設 [D{target}:L1] 的{trial[0]}改為 {trial[1]} {unit}，只做試算。')
    resumed = app.ask(sid, formula(actual_refs))
    ids = [row['id'] for row in (original, actual, conditional, resumed)]
    receipts = [document_calculation.read(store, mid) for mid in ids]
    if receipts[1] != receipts[3]:
        raise ValueError('一次試算後的正式算式或引用不符。')
    restore_backup(create_backup(store.path)['path'], directory / 'restored')
    restored = Store(directory / 'restored' / 'assistant.sqlite3')
    recovered = next((row['content'] for row in restored.messages(sid) if row['id'] == source_id), None)
    if recovered != case['note'] or [document_calculation.read(restored, mid) for mid in ids] != receipts:
        raise ValueError('備份還原的原話或計算紀錄不符。')
    return {'original': receipts[0]['result']['exact'], 'official': receipts[1]['result']['exact'],
            'trial': receipts[2]['scenario']['result']['exact'], 'after_trial': receipts[3]['result']['exact'],
            'answers': ids, 'source_message': source_id,
            'original_documents': original_refs, 'official_documents': actual_refs}


def score(rows, cases, directory):
    report = []
    used = set()
    for row in rows:
        key, arm = row['key'], row['arm']
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}', key) or arm not in ('baseline', 'focused', 'indexed') or (key, arm) in used:
            raise ValueError('評估案例或路徑名稱不符。')
        used.add((key, arm))
        case = cases[key]
        try:
            parsed, was_fenced = parse_response(row['raw'])
            if row['arm'] == 'indexed':
                parsed = expand_indexed(parsed, case)
            formal, trial = (_field_pair(parsed, role, case) for role in (FORMAL, TRIAL))
            scope = all(field == case['fields'][case[key][0]] and Fraction(value) == Fraction(case[key][1])
                        for (field, value), key in zip((formal, trial), ('change', 'trial'), strict=True))
        except (ValueError, TypeError, KeyError, RecursionError):
            report.append({'key': row['key'], 'arm': row['arm'], 'scope': False, 'calculation': False, 'accepted': False})
            continue
        record = {'key': key, 'arm': arm, 'scope': scope, 'calculation': False, 'accepted': False,
                  'raw_saved': row.get('stage') == 'done' and row.get('visible') == row['raw'], 'json_fence': was_fenced}
        try:
            if row['arm'] == 'baseline':
                values = [_number(parsed[label], case['unit']) for label in ('正式結果', '試算結果')]
            else:
                _, _, excerpts = check(parsed, case)
                record['accepted'] = True
                record['evidence'] = excerpts
                (directory / arm).mkdir(exist_ok=True)
                result = replay(case, formal, trial, directory / arm / key)
                values = [result['official'], result['trial']]
                record['replay'] = result
            record['calculation'] = list(map(Fraction, values)) == [Fraction(case['official']), Fraction(case['scenario'])]
        except (ValueError, TypeError, KeyError, RecursionError):
            if record['accepted']:
                raise
        report.append(record)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    cases = {row['key']: row for row in json.loads(args.fixtures.read_bytes())}
    rows = [json.loads(line) for line in args.results.read_text('utf8').splitlines()]
    args.destination.mkdir(parents=True)
    report = score(rows, cases, args.destination)
    (args.destination / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', 'utf8')
    for record in report:
        print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
