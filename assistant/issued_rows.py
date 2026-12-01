"""Project explicitly listed CSV records and bind a correction to one cell."""
import re
import unicodedata

from . import artifacts
from .context import _instruction_text

_START = re.compile(r'(?:^|[。；;！？!?，,\n])\s*(?:請)?(?:只(?:辦理|處理|選取|辦|查|選|看|取)|'
                    r'(?:同時|分別)(?:處理|查詢|查看|選取))\s*')
_JOIN = re.compile(r'\s*(?:以及|與|和|及|跟|、)\s*')
_LABEL = re.compile(r'\s*(?:「([^」\n]{1,120})」|([\w .()/％%+-]{1,120}?))\s*(?=以及|與|和|及|跟|、|$)')
_COLUMNS = re.compile(r'(?:^|[。；;，,\n])\s*(?:請)?(?:逐(?:班|列|組|項)|分別|各自)?'
                      r'(?:核對|查詢|查看|查出|取出|列出|比較)\s*')
_EXCLUDE = re.compile(r'(?:^|[。；;，,\n])\s*(?:請)?(?:排除|不含|略過|(?:不要|不用|不必)(?:再)?'
                      r'(?:列出|列入|納入|處理|顯示|提供|查詢|查|辦|列))\s*')


def _labels(text):
    labels = []
    at = 0
    while token := _LABEL.match(text, at):
        name = token[1] or token[2].strip()
        if not name or (not token[1] and re.search(r'除了|以外|除外|排除|不含|不要|或者|或是|或', name)):
            return []
        labels.append(name)
        at = token.end()
        if at == len(text):
            return labels
        at = _JOIN.match(text, at).end()
    return []


def _clauses(question, start):
    # Mask quotes when finding instructions and punctuation, but keep exact
    # original spellings (including fullwidth identifiers) for matching cells.
    visible = _instruction_text(question, mask_unclosed=True)
    for match in start.finditer(question):
        word = match[0].strip('。；;！？!?，,\n ')
        pos = match.start() + match[0].find(word)
        offset = len(unicodedata.normalize('NFKC', question[:pos]))
        if not visible.startswith(word.strip(), offset):
            continue
        rest = question[match.end():]
        # A Chinese list comma is a separator within the list, unlike ，.
        part = re.match(r'(?:「[^」\n]*」|[^「。；;！？!?，,\n])*', rest)[0]
        yield part.strip()


def project(question, header, rows):
    groups = list(_clauses(question, _START))
    checks = list(_clauses(question, _COLUMNS))
    if not groups:
        # Also accept a list that directly qualifies a list of known columns,
        # e.g. 核對「晨班」與「晚班」的集合時間和人數.
        for clause in checks:
            for i, char in enumerate(clause):
                if char != '的':
                    continue
                keys = _labels(clause[i+1:])
                if keys and all(key in header for key in keys) and len(_labels(clause[:i])) >= 2:
                    groups.append(clause[:i])
    plain = [re.sub(r'「[^」]*」', '', g) for g in groups]
    if any(re.search(r'以外|除外|排除|不含|不要|或', g) for g in plain):
        return {}
    if not any(_JOIN.search(g) for g in plain):
        return None
    if len(groups) != 1:
        return {}
    names = _labels(groups[0])
    if not 2 <= len(names) <= 12 or len(names) != len(set(names)):
        return {}
    # A separator inside an unquoted real name must not silently turn that
    # name into requests for other rows.
    if any(r[0] and _JOIN.search(r[0]) and r[0] in plain[0] for r in rows):
        return {}
    columns = []
    for clause in checks:
        # A modifier such as 兩班各自的 may precede a complete column list.
        candidates = [('', clause), *[(clause[:i], clause[i+1:]) for i, char in enumerate(clause) if char == '的']]
        for subject, candidate in candidates:
            keys = _labels(candidate)
            if keys and all(k in header for k in keys):
                if (subject and _labels(subject) != names and not re.fullmatch(
                        r'(?:(?:各|每|兩|二|三|四|五|六|七|八|九|十|\d{1,2})(?:個)?(?:列|項|組|班|筆|班別))?'
                        r'(?:各自|各|分別)?', subject)):
                    return {}
                columns.extend(k for k in keys if k != header[0] and k not in columns)
                break
    for exclusion in _clauses(question, _EXCLUDE):
        excluded = _labels(exclusion)
        if not excluded or not all(key in names or key in header or any(r[0] == key for r in rows) for key in excluded):
            return {}
        columns = [key for key in columns if key not in excluded]
        names = [name for name in names if name not in excluded]
    if not names or not 1 <= len(columns) <= 16:
        return {}
    indices = [header.index(k) for k in columns]
    selected = []
    for name in names:
        matches = [row for row in rows if row[0] == name]
        if len(matches) == 1:
            values = {key: matches[0][i] for key, i in zip(columns, indices)
                      if artifacts.bounded_scalar(matches[0][i])}
            selected.append({'name': name, 'match': 'unique', 'values': values})
        else:
            selected.append({'name': name, 'match': 'duplicate' if matches else 'missing'})
    return {'row_key': header[0], 'columns': columns, 'rows': selected}


def correction(question, group):
    unchanged = (r'(?:其餘|其他)(?:條件|欄位|資料)?(?:照舊|不變|沿用(?:剛才核對的)?原表值)'
                 r'(?:[，,。]\s*(?:原本)?空白(?:的)?欄位仍標為「?待確認」?)?')
    head = re.fullmatch(r'\s*(?:更正(?:一下)?|更新)[，,：:\s]*(.+?)[。.]?\s*'
                        rf'(?:(?:[，,；;。]\s*)?{unchanged}[。.]?)?\s*', question)
    if not head or len(question) > 400:
        return None
    edits = []
    for row in group['rows']:
        if row['match'] != 'unique':
            continue
        name = re.escape(row['name'])
        for field in group['columns']:
            key = re.escape(field)
            match = re.fullmatch(rf'(?:「{name}」|{name})\s*的\s*(?:「{key}」|{key})\s*'
                                 r'(?:改為|改成|更正為)\s*(?:「([^」\n]{1,120})」|'
                                 r'(\d+(?:[.:/-]\d+)*(?:\s*(?:人|份|件|盒|箱|台|組))?))', head[1])
            if match:
                edits.append({'row': row['name'], 'field': field, 'value': match[1] or match[2]})
    return edits[0] if len(edits) == 1 else None
