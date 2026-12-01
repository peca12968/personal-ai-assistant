"""Read the saved wording for the current tone on an explicit chat request."""
import re

from . import companion_profile, local_answer_receipts


MODE = 'local_profile_tone_read'
FIELD = 'profile_tone_read'
_TONE = r'(?:我)?(?:目前|現在)(?:已)?(?:儲存|存下)的(?:夥伴)?(?:回覆風格|說話風格|語氣)'
_REQUEST = re.compile(
    rf'(?:請)?(?:逐字|完整)?(?:列出|照錄|寫出|讀出){_TONE}(?:的?原文)?[。！]?'
    rf'|{_TONE}(?:原文|的完整措辭)?(?:是什麼|是哪一項)[？?]'
    r'(?:\s*(?:請)?(?:完整照錄|只回原文|不要縮短)[。！]?)?'
)
_MISSING = '目前沒有儲存語氣偏好。'


def matches(question):
    return isinstance(question, str) and _REQUEST.fullmatch(question) is not None


def capture(db, question):
    if not matches(question):
        raise ValueError('讀取已儲存語氣的請求不符。')
    profile = companion_profile.read_profile(db)
    label = companion_profile.OPTIONS['tone'][profile['settings']['tone']] if profile['revision'] else None
    return {'request': question, 'revision': profile['revision'], 'label': label}


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) != {'request', 'revision', 'label'}
            or not matches(plan['request']) or type(plan['revision']) is not int or plan['revision'] < 0):
        raise ValueError('語氣讀取紀錄與原問不符。')
    label = plan['label']
    if (plan['revision'] == 0 and label is not None
            or plan['revision'] > 0 and (not isinstance(label, str) or not 1 <= len(label) <= 100
                                        or label != label.strip() or not label.isprintable())):
        raise ValueError('語氣原文與儲存狀態不符。')
    output = label if label is not None else _MISSING
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('語氣讀取紀錄格式不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or question != expected['plan']['request']:
        raise ValueError('回答與當時儲存的語氣原文不符。')
    return receipt


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate)
