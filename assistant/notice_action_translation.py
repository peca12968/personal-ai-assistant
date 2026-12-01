"""Preserve an explicitly stated action in a recognized English notice frame."""
import re


REPAIRED = 'notice_action_translation_v1'
_ACTION = r'(?P<action>批量印製|大量製作|開放(?:公眾|民眾)下載|公開下載|(?:僅供|只供)員工下載)'
_CHECKS = r'(?P<check_verb>核對|查核|確認|檢查|比對)(?P<checks>[\u3400-\u9fffA-Za-z0-9 ()（）·-]{2,90}?)'
_SUBJECT = r'(?P<subject>[\u3400-\u9fffA-Za-z0-9 ()（）·-]{2,64})'
_SOURCE = (
    re.compile(rf'(?:先)?{_CHECKS}(?:之後|後)[，,]才(?:可|能){_ACTION}{_SUBJECT}。?'),
    re.compile(rf'要{_ACTION}{_SUBJECT}[，,](?:必須|須|需)先{_CHECKS}。?'),
)
_CHINESE_CONFLICT = re.compile(r'但|未經|尚未|不(?:需|必|得|能|可)|無須|禁止|之?後|才可|再(?:核對|確認)|或(?:者)?')
_CHINESE_EXTRA_ACTION = re.compile(r'印製|製作|下載|上傳|寄送|刪除|並(?:且|再)|以及')
_ACTION_TYPE = {
    '批量印製': 'print', '大量製作': 'produce', '公開下載': 'public',
    '開放公眾下載': 'public', '開放民眾下載': 'public', '僅供員工下載': 'staff', '只供員工下載': 'staff',
}
_FRAME = (
    re.compile(r'^(?:Please )?(?:check|verify|confirm|inspect|review|compare) [^,.!?;]+? before (?P<action>[^,.!?;]+)\.$', re.I),
    re.compile(r'^After (?:checking|verifying|confirming|inspecting|reviewing|comparing) [^,.!?;]+, (?P<action>[^,.!?;]+)\.$', re.I),
    re.compile(r'^Only after (?:checking|verifying|confirming|inspecting|reviewing|comparing) [^,.!?;]+? '
               r'(?P<action>(?:can|may) [^,.!?;]+)\.$', re.I),
    re.compile(r'^(?P<action>[^,.!?;]+?) (?:only )?after (?:checking|verifying|confirming|inspecting|reviewing|comparing) [^,.!?;]+\.$', re.I),
    re.compile(r'^To (?P<action>[^,.!?;]+), (?:first (?:check|verify|confirm|inspect|review|compare) [^,.!?;]+|'
               r'[^,.!?;]+ must (?:first )?be (?:checked|verified|confirmed|inspected|reviewed|compared)(?: first)?)\.$', re.I),
)
_ITEM = r"(?P<item>[A-Za-z0-9][A-Za-z0-9 '’/()–-]*?)"
_MODAL = r'(?:(?:you|we) (?:(?:may|can|must|should) )?)?'
_ACTION_FORMS = (
    (re.compile(rf'{_MODAL}(?:start(?:ing)?|begin(?:ning)?|proceed(?:ing)? with) '
                rf'(?P<slot>bulk printing|batch printing|mass production|bulk manufacturing) of {_ITEM}', re.I),
     {'print': 'bulk printing', 'produce': 'mass production'}),
    (re.compile(rf'(?P<slot>bulk printing|batch printing|mass production|bulk manufacturing) '
                rf'of {_ITEM} (?:can|may) (?:begin|start|proceed)', re.I),
     {'print': 'bulk printing', 'produce': 'mass production'}),
    (re.compile(rf'{_ITEM} (?:can|may|must|should) (?:only )?be (?P<slot>mass-printed|batch-printed|mass-produced)', re.I),
     {'print': 'mass-printed', 'produce': 'mass-produced'}),
    (re.compile(rf'(?:can|may) {_ITEM} be (?P<slot>mass-printed|batch-printed|mass-produced)', re.I),
     {'print': 'mass-printed', 'produce': 'mass-produced'}),
    (re.compile(rf'{_MODAL}mak(?:e|ing) {_ITEM} (?P<slot>publicly available|available(?: only to (?:employees|staff))?) for download', re.I),
     {'public': 'publicly available', 'staff': 'available only to staff'}),
    (re.compile(rf'{_ITEM} (?:can|may|must|should) be (?P<slot>publicly downloaded|downloaded(?: by (?:(?:the )?public|(?:employees|staff) only))?)', re.I),
     {'public': 'downloaded by the public', 'staff': 'downloaded by staff only'}),
    (re.compile(rf'{_MODAL}allow(?:ing)? (?P<slot>the public|(?:only )?(?:employees|staff)) to download {_ITEM}', re.I),
     {'public': 'the public', 'staff': 'only employees'}),
)
_MEANINGS = {
    'bulk printing': 'print', 'batch printing': 'print', 'mass production': 'produce',
    'bulk manufacturing': 'produce', 'mass-printed': 'print', 'batch-printed': 'print', 'mass-produced': 'produce',
    'publicly available': 'public', 'available only to staff': 'staff', 'available only to employees': 'staff',
    'publicly downloaded': 'public', 'downloaded by the public': 'public', 'downloaded by public': 'public',
    'downloaded by staff only': 'staff', 'downloaded by employees only': 'staff',
    'the public': 'public', 'only employees': 'staff', 'only staff': 'staff',
}
_NEGATION = r"not|never|cannot|can't|without|unless|instead|except|or|but"
_PREREQUISITE_CONFLICT = re.compile(rf'\b(?:{_NEGATION})\b', re.I)
_ENGLISH_CONFLICT = re.compile(
    rf"\b(?:{_NEGATION}|and|only|then|while|although|before|after|"
    r"download(?:ed|ing)?|print(?:ed|ing)?|produc(?:e|ed|tion)|manufactur(?:e|ed|ing)|allow(?:ed|ing)?|"
    r"start|begin|make|publish|release)\b", re.I,
)


def source_frame(text):
    for pattern in _SOURCE:
        match = pattern.fullmatch(text.strip(' \t'))
        if (match and not any(_CHINESE_CONFLICT.search(match[k]) for k in ('checks', 'subject'))
                and not _CHINESE_EXTRA_ACTION.search(match['subject'])):
            return match
    return None


def source_action(text):
    if match := source_frame(text):
        return _ACTION_TYPE[match['action']]
    return None


def repair(text, english):
    """Return a changed English line only if the action span is unambiguous."""
    action = source_action(text)
    if not action or not isinstance(english, str) or len(english) > 500 or not english.isprintable():
        return None
    frame = next((match for pattern in _FRAME if (match := pattern.fullmatch(english))), None)
    if frame is None:
        return None
    start, end = frame.span('action')
    # The framing "Only after ..." is separate from the rights of the downloader.
    if _PREREQUISITE_CONFLICT.search(english[:start] + english[end:]):
        return None
    for pattern, replacements in _ACTION_FORMS:
        candidate = pattern.fullmatch(frame['action'])
        if candidate is None or action not in replacements:
            continue
        if _MEANINGS.get(candidate['slot'].lower()) == action:
            return None
        if _ENGLISH_CONFLICT.search(candidate['item']):
            return None
        left, right = candidate.span('slot')
        replacement = replacements[action]
        if start + left == 0 and candidate['slot'][0].isupper():
            replacement = replacement[0].upper() + replacement[1:]
        return english[:start + left] + replacement + english[start + right:]
    return None
