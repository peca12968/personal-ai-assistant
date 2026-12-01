"""Conservative action checks for bounded synthetic instruction translations."""
import re

from assistant.acceptance import strict_json


_LEADING_CHECK = re.compile(r'^(?:please )?(?:first )?(?:check|verify|confirm|review|inspect|compare)\b',re.I)
_AFTER_CHECK = re.compile(r'^(?:only )?(?:after|once|upon)\b',re.I)
_HANDOFF = re.compile(r'\b(?:and then|then|before|prior to)\b',re.I)
_PREREQUISITE = re.compile(r'\b(?:only after|after|once|before|upon)\b',re.I)
_LEADING_PERMISSION = re.compile(r'^(?:please )?(?:(?:you|we) (?:(?:may|can|should|must) )?)?(?:then )?',re.I)
_UNRESOLVED = re.compile(r"\b(?:not|never|cannot|can't|while|although|but|unless|instead|disabled)\b",re.I)

_PRINT = re.compile(
    r'^(?:(?:begin|start|resume|continue|proceed with|beginning|starting|proceeding with) (?:the )?'
    r'(?:bulk|batch|mass) printing\b|(?:bulk|batch)[ -]printing\b|(?:batch[- ]print|bulk[- ]print)\b|'
    r'print(?:ing)?\b[^.;]{0,100}\bin (?:bulk|batches|large runs)\b)',re.I)
_MANUFACTURE = re.compile(
    r'^(?:(?:begin|start|resume|continue|proceed with|beginning|starting|proceeding with) (?:the )?'
    r'(?:mass production|bulk manufacturing)\b|(?:mass production|bulk manufacturing)\b|'
    r'(?:produce|manufacture)\b[^.;]{0,100}\bin (?:bulk|batches)\b)',re.I)
_DOWNLOAD_GOVERNOR = re.compile(
    r'^(?:mak\w*|allow\w*|open\w*|releas\w*|enabl\w*|publish\w*|provid\w*|giv\w*|offer\w*|grant\w*|'
    r'(?:the )?(?:general )?public|(?:only )?(?:authorized |internal )?staff)\b',re.I)
_PUBLIC = re.compile(
    r'\b(?:publicly (?:available for download|downloadable)|public downloads?|downloads? (?:for|to) (?:the )?(?:general )?public|'
    r'public for download|(?:open|available) to the public for download|public access to download|'
    r'(?:the )?(?:general )?public(?:\s+(?:may|can|to))?\s+download)\b',re.I)
_RESTRICTED = re.compile(
    r'\b(?:staff[ -]only downloads?|internal[ -]only downloads?|downloads? restricted to (?:authorized )?staff|'
    r'for download (?:by|for) (?:authorized )?staff only|available only to (?:authorized )?staff for download|'
    r'only (?:authorized )?staff (?:may|can|to)?\s*download|download(?:s|able)?[^.;]{0,45}staff only)\b',re.I)


def delivered_action(text):
    """Find the governed action in common prerequisite-first and action-first forms."""
    text=' '.join(text.strip().split()).rstrip('.!?')
    if _LEADING_CHECK.search(text):
        connector=_HANDOFF.search(text)
        if not connector:return ''
        text=text[connector.end():]
    elif _AFTER_CHECK.search(text):
        comma=text.find(',')
        if comma<0:return ''
        text=text[comma+1:]
    else:
        prerequisite=_PREREQUISITE.search(text)
        if not prerequisite or prerequisite[0].casefold()=='before':return ''
    text=_PREREQUISITE.split(text,maxsplit=1)[0].strip(' ,;')
    return _LEADING_PERMISSION.sub('',text,count=1)


def classified_action(text):
    action=delivered_action(text)
    if _UNRESOLVED.search(action):return None
    if _PRINT.search(action):return 'print'
    if _MANUFACTURE.search(action):return 'manufacture'
    if not _DOWNLOAD_GOVERNOR.search(action):return None
    public=bool(_PUBLIC.search(action))
    restricted=bool(_RESTRICTED.search(action))
    if public==restricted:return None
    return 'public' if public else 'staff'


def audited_answer(answer, expected):
    try:
        data=strict_json(answer)
    except ValueError:
        return False
    return (isinstance(data,dict) and set(data)=={'translation'} and isinstance(data['translation'],str)
            and bool(data['translation'].strip()) and len(data['translation'].splitlines())==1
            and classified_action(data['translation'])==expected)
