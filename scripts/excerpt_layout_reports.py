"""Read a paired same-name excerpt benchmark without running either model arm."""
import hashlib

from scripts.evaluation_reports import canonical_digest, digest, strict_json
from scripts.native_web_reports import revision


MODE = 'same_name_excerpt_layout_comparison_v1'
SUITE_SHA256 = '1f731335ef69dd4e61c5723bc72cda886d3ade3cb3f8c8bd0b7180bc1787dbb0'
BASELINE_ROUTE = 'current_source_without_shared_excerpt_text'
MODELS = {'qwen38-27b-bf16': 'Qwen3.8-27B BF16', 'qwen38-27b-q8-0': 'Qwen3.8-27B Q8_0'}
CASES = {'separate_revised_value': '兩版分別引用', 'one_line_changed': '其中一行變更',
         'missing_range_stays_missing': '缺行仍回報未提供'}
ARMS = ('prior', 'shared')
TEXT_REFERENCE_MARKER = 'excerpts 的 text_ref 是前列序'
_INVALID = '同名文件對照的案例、實際請求指紋或備份還原證據不符。'


def source_texts(suite, case):
    shared = (suite['common_line_a'] + suite['common_line_b']) * 11
    return ['\n'.join(line for line in (shared, second, third) if line is not None)
            for second, third in zip(case['second_line'], case['third_line'], strict=True)]


def question_and_expected(case, document_ids):
    ids = dict(zip(('old', 'new'), document_ids, strict=True))
    expected = {key: [value, citation.format(**ids) if citation else None]
                for key, (value, citation) in case['expected'].items()}
    return case['question'].format(**ids), expected


def exact_answer(answer, expected):
    try:
        value = strict_json(answer)
    except ValueError:
        return False
    return isinstance(value, dict) and value == expected and list(value) == list(expected)


def _check_request(attempt, model, question):
    request = attempt['request']
    if not isinstance(request, dict) or request.get('model') != model:
        raise ValueError(_INVALID)
    messages = request.get('messages')
    if (not isinstance(messages, list) or not 2 <= len(messages) <= 64
            or any(not isinstance(row, dict) or set(row) != {'role', 'content'}
                   or row['role'] not in ('system', 'user', 'assistant') or not isinstance(row['content'], str) for row in messages)
            or not any(row['role'] == 'user' and question in row['content'] for row in messages)
            or (any(row['role'] == 'system' and TEXT_REFERENCE_MARKER in row['content'] for row in messages)
                is not attempt['shares_text'])
            or canonical_digest(request) != attempt['request_sha256']
            or canonical_digest({key: value for key, value in request.items() if key != 'messages'}) != attempt['settings_sha256']):
        raise ValueError(_INVALID)


def _checked_attempt(attempt, case, documents, model):
    if (not isinstance(attempt, dict) or set(attempt) != {
            'document_ids', 'documents', 'question', 'answer', 'input_tokens', 'output_tokens', 'elapsed_ms',
            'settings_sha256', 'document_context', 'request', 'request_sha256', 'shares_text', 'restored', 'model_calls'}
            or not isinstance(attempt['document_ids'], list) or len(attempt['document_ids']) != 2
            or any(type(item) is not int or not 0 < item < 10**12 for item in attempt['document_ids'])
            or attempt['document_ids'][0] == attempt['document_ids'][1] or attempt['documents'] != documents
            or any(not digest(attempt[key]) for key in ('settings_sha256', 'document_context', 'request_sha256'))
            or type(attempt['shares_text']) is not bool or attempt['restored'] is not True
            or type(attempt['model_calls']) is not int or attempt['model_calls'] != 1
            or any(type(attempt[key]) is not int or not 0 < attempt[key] <= 10**7
                   for key in ('input_tokens', 'output_tokens', 'elapsed_ms'))
            or not isinstance(attempt['answer'], str) or not 0 < len(attempt['answer']) <= 8000):
        raise ValueError(_INVALID)
    question, expected = question_and_expected(case, attempt['document_ids'])
    if attempt['question'] != question:
        raise ValueError(_INVALID)
    _check_request(attempt, model, question)
    return exact_answer(attempt['answer'], expected)


def summarize(report, suite_bytes):
    if (hashlib.sha256(suite_bytes).hexdigest() != SUITE_SHA256 or not isinstance(report, dict)
            or set(report) != {'mode', 'case_sha256', 'baseline_revision', 'baseline_route', 'layout_source_sha256',
                               'model', 'model_revision', 'cases'}
            or report['mode'] != MODE or report['case_sha256'] != SUITE_SHA256 or report['baseline_route'] != BASELINE_ROUTE
            or not isinstance(report['model'], str) or report['model'] not in MODELS
            or not revision(report['model_revision']) or not digest(report['layout_source_sha256'])
            or not isinstance(report['cases'], list) or len(report['cases']) != len(CASES)):
        raise ValueError(_INVALID)
    suite = strict_json(suite_bytes)
    if report['baseline_revision'] != suite['baseline']:
        raise ValueError(_INVALID)
    cases = []
    for row, case in zip(report['cases'], suite['cases'], strict=True):
        if not isinstance(row, dict) or set(row) != {'case', *ARMS} or row['case'] != case['id']:
            raise ValueError(_INVALID)
        documents = [hashlib.sha256(content.encode('utf-8')).hexdigest() for content in source_texts(suite, case)]
        prior, shared = (row[arm] for arm in ARMS)
        prior_exact = _checked_attempt(prior, case, documents, report['model'])
        shared_exact = _checked_attempt(shared, case, documents, report['model'])
        if any(prior[key] != shared[key] for key in ('document_ids', 'settings_sha256', 'document_context')):
            raise ValueError(_INVALID)
        same_request = prior['request_sha256'] == shared['request_sha256']
        saved = prior['input_tokens'] - shared['input_tokens']
        layout_passed = (not same_request and saved > 0) if case['shares_text'] else (same_request and saved == 0)
        cases.append({
            'case': case['id'], 'question': shared['question'], 'documents': documents,
            'passed': shared_exact and not prior['shares_text'] and shared['shares_text'] is case['shares_text'] and layout_passed,
            **{arm: {key: row[arm][key] for key in ('answer', 'input_tokens', 'output_tokens', 'elapsed_ms')}
               | {'exact': exact} for arm, exact in zip(ARMS, (prior_exact, shared_exact), strict=True)},
        })
    return {'model': report['model'], 'revision': report['model_revision'], 'baseline': report['baseline_revision'],
            'layout_source_sha256': report['layout_source_sha256'], 'cases': cases}
