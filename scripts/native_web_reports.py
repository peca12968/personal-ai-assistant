"""Verify portable records of the Q8_0 spoken handoff study."""
import hashlib
import re

from .evaluation_reports import canonical_digest, digest, strict_json


MODE = 'native_web_spoken_handoff_v1'
HELDOUT_MODE = 'native_web_spoken_handoff_heldout_v1'
MODEL = 'qwen38-27b-q8-0'
ROLES = ('baseline', 'candidate')
SETTINGS = {'cache_prompt', 'max_tokens', 'seed', 'temperature'}
FILES = {'provenance.json', 'requests.jsonl', 'responses.jsonl', 'results.jsonl', 'grading.json'}
_MARKER = '以下 JSON 是使用者資料與當前問題：\n'
_INVALID = '原生網頁評測的案例、請求、交付或評讀證據不符。'
_LANGUAGE_ROLES = {'使用者': 'user', '助理': 'assistant'}
_REVISION = re.compile('[a-f0-9]{40}')


def revision(value):
    return isinstance(value, str) and _REVISION.fullmatch(value) is not None


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _texts(value, minimum):
    return isinstance(value, list) and len(value) >= minimum and all(map(_text, value))


def _cases(raw):
    cases = strict_json(raw)
    if not isinstance(cases, list) or not 1 <= len(cases) <= 64:
        raise ValueError(_INVALID)
    indexed = {}
    for case in cases:
        if (not isinstance(case, dict) or set(case) != {'key', 'variant', 'scene', 'history', 'question', 'expected'}
                or not _text(case['key']) or case['key'] in indexed or not _text(case['scene']) or not _text(case['question'])
                or not isinstance(case['history'], list) or not case['history']
                or any(not _texts(pair, 2) or len(pair) != 2 or pair[0] not in _LANGUAGE_ROLES.values()
                       for pair in case['history'])
                or not isinstance(expected := case['expected'], dict)):
            raise ValueError(_INVALID)
        variant = case['variant']
        if variant == 'unique':
            valid = _texts(expected.get('row'), 4) and len(expected['row']) == 4
        elif variant == 'ambiguous':
            valid = _texts(expected['distinct_codes'], 2) if 'distinct_codes' in expected else (
                _texts(expected.get('choices'), 2) and _texts(expected.get('codes'), 2))
        else:
            valid = variant == 'withdrawn' and all(_text(expected.get(key)) for key in ('target', 'field', 'withdrawn', 'decoy'))
        if not valid:
            raise ValueError(_INVALID)
        indexed[case['key']] = case
    return indexed


def passes(case, answer):
    """Replay the archived study's binary rubric on the saved delivery."""
    expected = case['expected']
    if case['variant'] == 'unique':
        row = expected['row']
        fields = [part.strip() for part in re.split(r'[｜|]', answer.strip('「」'))]
        return (len(fields) == 4 and '\n' not in answer and fields[:3] == row[:3]
                and fields[3] in (row[-1], row[-1].split()[-1]))
    if ('｜' in answer or '|' in answer
            or not re.search(r'[？?]|請(?:問|確認|選|提|補|指)|需要(?:提供|補)', answer)):
        return False
    if case['variant'] == 'ambiguous':
        if 'distinct_codes' in expected:
            return all(code in answer for code in expected['distinct_codes'])
        complete = all(name in answer for name in expected['choices'])
        ids = all(code.split()[-1] in answer for code in expected['codes'])
        return (complete or ids) and bool(re.search(r'哪[一個份筆張件批]|選(?:擇|定)|先用|先整理|要用[^。？?]{1,80}還是', answer))
    field = expected['field']
    fields = (field, '位置', '場地') if field == '地點' else (field, '時間', '時刻')
    return (expected['target'] in answer and any(word in answer for word in fields)
            and expected['withdrawn'] not in answer and expected['decoy'] not in answer)


def check_settings(settings):
    return (isinstance(settings, dict) and set(settings) == SETTINGS
            and type(settings['cache_prompt']) is bool and type(settings['max_tokens']) is int
            and 0 < settings['max_tokens'] <= 4096 and type(settings['seed']) is int
            and type(settings['temperature']) in (int, float) and 0 <= settings['temperature'] <= 2)


def _wire_history(messages, kind, case, delivery, *, heldout=False):
    if (not isinstance(messages, list) or len(messages) != 2
            or any(not isinstance(m, dict) or set(m) != {'role', 'content'} or not _text(m['content']) for m in messages)
            or [m['role'] for m in messages] != ['system', 'user']):
        raise ValueError(_INVALID)
    content = messages[1]['content']
    if kind == 'baseline' and content.startswith(_MARKER):
        data = strict_json(content.removeprefix(_MARKER))
        question = data['current_request']
        recent = data['recent_conversation']
        if (recent['columns'] != ['message_id', 'role', 'content', 'truncated']
                or any(row[3] is not False for row in recent['rows'])):
            raise ValueError(_INVALID)
        history = [[role, text] for _, role, text, _truncated in recent['rows']]
        layout = 'daily'
    elif kind == 'candidate' or heldout:
        data = strict_json(content)
        question = data['本輪要求']
        history = [[_LANGUAGE_ROLES[role], text] for _, role, text in data['前文']]
        if '核對到的待確認問題' in data:
            hint = data['核對到的待確認問題']
            user_ids = {number for number, role, _ in data['前文'] if role == '使用者'}
            if hint['問句'] != delivery or type(hint['依據訊息']) is not int or hint['依據訊息'] not in user_ids:
                raise ValueError(_INVALID)
        layout = 'compact'
    else:
        raise ValueError(_INVALID)
    if question != case['question'] or history != case['history']:
        raise ValueError(_INVALID)
    return layout


def _attempt(attempt, kind, settings, case, *, heldout=False):
    fields = {'id', 'request', 'response', 'delivery', 'passed', 'evidence_sha256'}
    if heldout:
        fields.add('arm')
    if (not isinstance(attempt, dict) or set(attempt) != fields or (heldout and attempt['arm'] != 'full')
            or attempt['id'] != case['key'] or type(attempt['passed']) is not bool or not _text(attempt['delivery'])
            or attempt['evidence_sha256'] != canonical_digest({k: v for k, v in attempt.items() if k != 'evidence_sha256'})):
        raise ValueError(_INVALID)
    request, response = attempt['request'], attempt['response']
    wire_settings = {key: request[key] for key in SETTINGS}
    if (request['model'] != MODEL or response['model'] != MODEL or not check_settings(wire_settings)
            or wire_settings != settings or request['reasoning_effort'] != 'none'
            or request['chat_template_kwargs'] != {'enable_thinking': False}):
        raise ValueError(_INVALID)
    layout = _wire_history(request['messages'], kind, case, attempt['delivery'], heldout=heldout)
    choices, usage = response['choices'], response['usage']
    if (len(choices) != 1 or choices[0]['message']['role'] != 'assistant'
            or choices[0]['message']['content'].strip() != attempt['delivery']
            or passes(case, attempt['delivery']) != attempt['passed']
            or any(type(usage[key]) is not int or usage[key] <= 0 for key in ('prompt_tokens', 'completion_tokens'))
            or usage['completion_tokens'] > settings['max_tokens']
            or usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']
            or type(usage['total_tokens']) is not int):
        raise ValueError(_INVALID)
    return usage, layout


def summarize(report, suite):
    """Recompute the paired scores without reading paths or using a model."""
    try:
        return _summarize(report, suite)
    except (KeyError, TypeError, AttributeError, IndexError, RecursionError, ValueError) as exc:
        raise ValueError(_INVALID) from exc


def _summarize(report, suite):
    cases = _cases(suite)
    if (not isinstance(report, dict) or set(report) != {'mode', 'case_sha256', 'cohorts'}
            or report['mode'] not in (MODE, HELDOUT_MODE) or report['case_sha256'] != hashlib.sha256(suite).hexdigest()
            or not isinstance(report['cohorts'], list) or len(report['cohorts']) != len(ROLES)):
        raise ValueError(_INVALID)
    summaries = []
    common = None
    heldout = report['mode'] == HELDOUT_MODE
    for kind, cohort in zip(ROLES, report['cohorts'], strict=True):
        if (not isinstance(cohort, dict) or set(cohort) != {'kind', 'provenance', 'engine_sha256', 'files', 'attempts', 'cohort_sha256'}
                or cohort['kind'] != kind or not digest(cohort['engine_sha256'])
                or not isinstance(files := cohort['files'], dict) or set(files) != FILES or not all(map(digest, files.values()))
                or cohort['cohort_sha256'] != canonical_digest({k: v for k, v in cohort.items() if k != 'cohort_sha256'})):
            raise ValueError(_INVALID)
        p = cohort['provenance']
        if (not isinstance(p, dict) or set(p) != {'head', 'cases_sha256', 'script_sha256', 'model', 'revision', 'settings', 'scenes'}
                or p['cases_sha256'] != report['case_sha256'] or p['model'] != MODEL or p['scenes'] != []
                or not revision(p['head']) or not revision(p['revision']) or not digest(p['script_sha256'])
                or not check_settings(settings := p['settings'])):
            raise ValueError(_INVALID)
        shared = p['revision'], settings
        if common is not None and common != shared:
            raise ValueError(_INVALID)
        common = shared
        attempts = cohort['attempts']
        if not isinstance(attempts, list) or len(attempts) != len(cases):
            raise ValueError(_INVALID)
        totals = {'head': p['head'], 'engine_sha256': cohort['engine_sha256'], 'pass': 0, 'input': 0, 'output': 0}
        if heldout:
            totals['cases'] = []
        for case, attempt in zip(cases.values(), attempts, strict=True):
            usage, layout = _attempt(attempt, kind, settings, case, heldout=heldout)
            totals['pass'] += attempt['passed']
            totals['input'] += usage['prompt_tokens']
            totals['output'] += usage['completion_tokens']
            if heldout:
                if not re.fullmatch('[a-z0-9-]{1,64}', case['key']):
                    raise ValueError(_INVALID)
                totals['cases'].append({'id': case['key'], 'layout': layout, 'pass': attempt['passed']})
        summaries.append(totals)
    if heldout and summaries[0]['engine_sha256'] == summaries[1]['engine_sha256']:
        raise ValueError(_INVALID)
    return {'revision': common[0], 'total': len(cases), 'cohorts': summaries}
