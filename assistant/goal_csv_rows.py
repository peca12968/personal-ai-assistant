"""Bind exact CSV rows to the active file and user confirmation evidence."""
import re

from .tasks import parse_csv


_NAME = r'「([^「」\x00\r\n]{1,80})」'
_DIRECTIVE = re.compile(rf'CSV\s*逐列核對[：:]\s*列名欄\s*{_NAME}\s*[、，,]\s*'
                        rf'答覆欄\s*{_NAME}\s*[、，,]\s*來源欄\s*{_NAME}[。]?')
_ID = r'[1-9][0-9]{0,11}'
_CITATION = re.compile(rf'\[D({_ID}):L({_ID})(?:-L({_ID}))?\]|\[(?:補充|更正)#{_ID}\]')
GUIDANCE = ('csv_row_check指定一份CSV及三個完整欄名。每列對應一個已核對答覆。'
            '確認問題用「對象的答覆欄名稱是誰／是什麼？」的完整欄名，並綁定該列應引用的文件行。'
            '列名照錄問題中的對象，答覆照錄現行值，來源欄只寫本列的文件行及答覆引用。'
            '可保留其他必要欄位及指定行序。撤回後沿用其他列已核對的值和引用。')


def requested(objective):
    matches = [tuple(value.strip() for value in match.groups()) for line in objective.splitlines()
               if (match := _DIRECTIVE.fullmatch(line.strip()))]
    if not matches:
        return None
    if len(matches) != 1 or len(set(matches[0])) != 3 or not all(matches[0]):
        raise ValueError('CSV 逐列核對請指定一組互不重複的完整欄名。')
    return dict(zip(('label', 'answer', 'source'), matches[0], strict=True))


def _range(document, start, end):
    return f'[D{document}:L{start}]' if start == end else f'[D{document}:L{start}-L{end}]'


def _expected_rows(plan, layout):
    from .work_plan_scope import full_confirmation_field

    active = {row['id'] for row in plan['items'] if row['state'] != 'superseded'}
    requirements = {row['id']: row for row in plan.get('evidence_requirements', ())
                    if row['id'] in active and 'confirmation_question' in row}
    confirmations = {row['id']: row['confirmation'] for row in plan.get('evidence_matches', ()) if 'confirmation' in row}
    if not requirements or not requirements.keys() <= confirmations.keys():
        raise ValueError('CSV 逐列核對需要每個確認項目的實際答覆及原文依據。')
    rows = {}
    suffix = '的' + layout['answer']
    for number, requirement in requirements.items():
        checked = confirmations[number]
        field = full_confirmation_field(checked['question'])
        if field.startswith('「') and field.endswith('」'):
            field = field[1:-1]
        label = field.removesuffix(suffix)
        if not field.endswith(suffix) or not label or label in rows:
            raise ValueError(f'CSV 項目 {number} 缺少唯一列名，請核對完整對象及答覆欄名。')
        ranges = requirement.get('ranges', ())
        if not ranges:
            raise ValueError(f'CSV「{label}」缺少需要核對的原文行。')
        sources = {_range(row['document_id'], row['start_line'], row['end_line']) for row in ranges}
        rows[label] = (checked['value'], sources | {checked['citation']})
    return rows


def check(layout, plan, name, content):
    if not name.casefold().endswith('.csv'):
        raise ValueError('此目標的逐列核對須交付一份 CSV。')
    header, rows = parse_csv(content.removeprefix('\ufeff'))
    if not all(column in header for column in layout.values()):
        raise ValueError('CSV 缺少指定的列名欄、答覆欄或來源欄。')
    label_col, answer_col, source_col = (header.index(layout[key]) for key in ('label', 'answer', 'source'))
    expected = _expected_rows(plan, layout)
    seen = set()
    for row in rows:
        label = row[label_col]
        if label not in expected or label in seen:
            raise ValueError(f'CSV 列名「{label[:80]}」重複或缺少對應的確認項目。')
        content_source = row[source_col]
        extra = _CITATION.sub('', content_source).strip(' \t\r\n、，,')
        tokens = {_range(match[1], match[2], match[3] or match[2]) if match[1] else match[0]
                  for match in _CITATION.finditer(content_source)}
        value, sources = expected[label]
        if row[answer_col] != value or tokens != sources or extra:
            raise ValueError(f'CSV「{label}」的答覆或引用與本列核對來源不符。')
        seen.add(label)
    if missing := expected.keys() - seen:
        raise ValueError('CSV 缺少已核對的列：' + '、'.join(sorted(missing)) + '。')
