"""Answer about saved local learning records without running a model."""
import re
import unicodedata

from .context import BRIEF_MESSAGE_PREFIX


MODE = 'local_web_learning_status'
FIELD = 'web_learning_status'
_QUESTION = re.compile(
    r'(?:請 *(?:查詢|查看|查) *)?(?:(?:目前|現在) *)?(?:本機模型|本機|LoRA) *'
    r'(?:(?:目前|現在) *)?(?:學習進度|微調進度|重載驗收進度|驗收進度|學(?:習)?到(?:哪裡|哪一步))'
    r'(?: *如何)?[。.!?]?', re.IGNORECASE,
)
_ID = re.compile(r'[0-9a-f]{32}')
_SHA = re.compile(r'[0-9a-f]{64}')
_INVALID = '本機學習進度與保存的查閱紀錄不符。'
_STAGES = {'prepared': '尚未開始', 'waiting': '紀錄停在等待閒置', 'baseline': '紀錄停在底座驗收',
           'training': '紀錄停在微調', 'converting': '紀錄停在轉檔', 'checking': '紀錄停在重載驗收',
           'cancelled': '已停止', 'interrupted': '曾中斷', 'failed': '未完成', 'stale': '待重新核對',
           'validated': '保存的驗收結果為通過', 'rejected': '未達採用條件', 'already_correct': '底座已符合未見題',
           'needs_new_holdout': '需更換驗收題'}
_FIT = {'adapter': '已核對此批次的權重更新紀錄與適配器檔案。',
        'checkpoint': '已核對此批次的權重更新紀錄與微調權重檔案。',
        'unverified': '此批次的權重更新紀錄或檔案待核對。',
        'none': '此批次尚無已保存的權重更新紀錄。'}
_GROUPS = {'holdout': ('未見題', 1, 2), 'retention': ('舊技能', 2, 4), 'examples': ('確認更正', 1, 8)}


def matches(question):
    return (isinstance(question, str) and len(question) <= 100 and
            _QUESTION.fullmatch(unicodedata.normalize('NFKC', question).strip()
                                .removeprefix(BRIEF_MESSAGE_PREFIX).lstrip()) is not None)


def capture(store, question, description):
    from .html_chat import ALIAS, model_reference
    from .qwen27_learning import latest_saved_summary

    reference = model_reference(description)
    selection = None
    if reference is not None:
        option = reference[0]
        batch = description.get('adapter_batch') if option == ALIAS and description.get('confirmed_batch') else None
        selection = {'option': option, 'batch': batch if isinstance(batch, str) and _ID.fullmatch(batch) else None}
    return {'request': question, 'selection': selection, 'latest': latest_saved_summary(store)}


def _checked_counts(counts, total, *, fields):
    if (not isinstance(counts, dict) or set(counts) != fields
            or type(counts['saved']) is not int or type(counts['matched']) is not int
            or not 0 <= counts['matched'] <= counts['saved'] <= total):
        raise ValueError(_INVALID)


def _group_line(score, totals):
    groups = score['groups']
    if not isinstance(groups, dict) or groups.keys() != _GROUPS.keys():
        raise ValueError(_INVALID)
    parts = []
    for group, (label, _, _) in _GROUPS.items():
        size, counts = totals[group], groups[group]
        _checked_counts(counts, size, fields={'saved', 'matched'})
        left = size - counts['saved']
        text = f'{label} {counts["matched"]}/{size}'
        parts.append(text + (f'（{left} 題尚未驗收）' if left else ''))
    if any(sum(counts[key] for counts in groups.values()) != score[key] for key in ('saved', 'matched')):
        raise ValueError(_INVALID)
    return ' · '.join(parts)


def evaluate(plan):
    from .html_chat import ALIAS, MODEL_OPTIONS

    if not isinstance(plan, dict) or set(plan) != {'request', 'selection', 'latest'} or not matches(plan['request']):
        raise ValueError(_INVALID)
    selection, latest = plan['selection'], plan['latest']
    label = '未能核對'
    if selection is not None:
        if (not isinstance(selection, dict) or set(selection) != {'option', 'batch'}
                or not isinstance(option := selection['option'], str) or option not in MODEL_OPTIONS):
            raise ValueError(_INVALID)
        label = MODEL_OPTIONS[option]['label']
        batch = selection['batch']
        if batch is not None:
            if option != ALIAS or not isinstance(batch, str) or not _ID.fullmatch(batch):
                raise ValueError(_INVALID)
            label += ' · LoRA ' + batch[:8]
    lines = ['查詢時聊天選用 ' + label + '。']
    if latest is None:
        lines.append('目前沒有可核對的本機微調批次。')
    else:
        fields = {'id', 'status', 'total', 'scores', 'can_reload', 'evidence_sha256'}
        detailed_fields = fields | {'fit', 'group_totals'}
        if (not isinstance(latest, dict) or set(latest) not in (fields, detailed_fields)
                or not isinstance(batch_id := latest['id'], str) or not _ID.fullmatch(batch_id)
                or not isinstance(digest := latest['evidence_sha256'], str) or not _SHA.fullmatch(digest)
                or not isinstance(status := latest['status'], str) or not re.fullmatch(r'[a-z_]{1,48}', status)
                or type(latest['can_reload']) is not bool
                or (latest['can_reload'] and status not in ('cancelled', 'interrupted'))
                or type(total := latest['total']) is not int or not 1 <= total <= 14
                or not isinstance(scores := latest['scores'], dict) or set(scores) != {'baseline', 'candidate'}):
            raise ValueError(_INVALID)
        lines.append(f'最近可核對的 BF16 驗收批次 {batch_id[:8]} · {_STAGES.get(status, "紀錄狀態待核對")}。')
        totals = None
        if latest.keys() == detailed_fields:
            totals, fit = latest['group_totals'], latest['fit']
            if (not isinstance(fit, str) or fit not in _FIT or not isinstance(totals, dict)
                    or totals.keys() != _GROUPS.keys()
                    or any(type(totals[key]) is not int or not low <= totals[key] <= high
                           for key, (_, low, high) in _GROUPS.items())
                    or sum(totals.values()) != total):
                raise ValueError(_INVALID)
            lines.append(_FIT[fit])
        for phase, name in (('baseline', '底座'), ('candidate', '重載')):
            score = scores[phase]
            _checked_counts(score, total, fields={'saved', 'matched', 'groups'} if totals else {'saved', 'matched'})
            lines.append(f'{name}已保存 {score["saved"]}/{total} 題，{score["matched"]} 題符合預期。')
            if totals:
                lines.append(name + '分項 · ' + _group_line(score, totals))
        if latest['can_reload']:
            left = total - scores['candidate']['saved']
            lines.append(f'尚有 {left} 題待重載驗收，可先從「本機模型學習」核對剩餘題目。' if left else
                         '已保存全部重載作答，批次仍待完成驗收判定。')
    output = '\n'.join(lines)
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt
