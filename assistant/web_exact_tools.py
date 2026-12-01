"""Run explicit date and unit operations in IIS chat with zero model calls."""
from decimal import Decimal
import re
import unicodedata

from . import date_tools, exact_math
from .document_units import SCALES


MODE = 'local_web_exact_tools'
FIELD = 'web_exact_tools'
_ERROR = '回答與保存的本機試算紀錄不符。'
_DATE = r'[0-9]{4}-[0-9]{2}-[0-9]{2}'
_WEEKDAY = re.compile(rf'(?:請 *)?(?:查詢? *)?(?P<date>{_DATE}) *(?:是 *)?(?:星期|週)幾[。?]?')
_OFFSET = re.compile(
    rf'(?:請 *)?(?:計算 *)?(?P<date>{_DATE}) *(?P<sign>加|減) *(?P<days>[0-9]{{1,4}}) *(?:個 *)?'
    rf'(?P<calendar>日曆天|平日)(?: *, *排除 *(?P<excluded>{_DATE}(?: *(?:、|,) *{_DATE}){{0,9}}))?[。.]?'
)
_UNITS = '|'.join(map(re.escape, sorted(SCALES, key=lambda unit: (-len(unit), unit))))
_CONVERT = re.compile(
    rf'(?:請 *)?(?:(?:將|把) *)?(?P<number>-?[0-9]{{1,18}}(?:[./][0-9]{{1,18}})?) *'
    rf'(?P<source>{_UNITS}) *換算 *(?:成|為) *(?P<target>{_UNITS})[。?]?'
)


def plan(question):
    if not isinstance(question, str) or len(question) > 200:
        return None
    text = unicodedata.normalize('NFKC', question).replace('−', '-')
    if match := _WEEKDAY.fullmatch(text):
        options = {'operation': 'weekday', 'date': match['date']}
    elif match := _OFFSET.fullmatch(text):
        options = {'operation': 'add', 'date': match['date'],
                   'days': int(match['days']) * (-1 if match['sign'] == '減' else 1),
                   'calendar': 'calendar' if match['calendar'] == '日曆天' else 'weekdays',
                   'excluded_dates': re.findall(_DATE, match['excluded'] or '')}
    elif match := _CONVERT.fullmatch(text):
        options = {'operation': 'convert', **match.groupdict()}
    else:
        return None
    return {'request': question, 'options': options}


def evaluate(saved):
    if (not isinstance(saved, dict) or (checked := plan(saved.get('request'))) is None or checked != saved):
        raise ValueError(_ERROR)
    options = saved['options']
    if options['operation'] == 'convert':
        source, target = options['source'], options['target']
        origin, factor = SCALES[source]
        destination, scale = SCALES[target]
        if origin != destination:
            raise ValueError(f'{source} 與 {target} 屬於不同類別，無法換算。')
        ratio = str(factor / scale)
        result = exact_math.calculate({'operation': 'product', 'values': [options['number'], ratio]})
        value = result['exact'] if result['rounded'] else format(Decimal(result['decimal']), 'f')
        output = f'{options["number"]} {source} = {value} {target}。'
        result['factor_exact'] = ratio
    else:
        result = date_tools.calculate(options)
        if options['operation'] == 'weekday':
            output = f'{result["date"]} 是{result["weekday"]}。'
        else:
            end = result['end']
            output = f'{end["date"]}（{end["weekday"]}）。起日不計入。'
            if options['calendar'] == 'weekdays':
                output += (f'平日以週一至週五計，跳過 {result["skipped_weekend_days"]} 個週末日'
                           f'與 {result["skipped_excluded_weekdays"]} 個明列排除日。')
    return output, {'plan': checked, 'result': result, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_ERROR)
    output, expected = evaluate(receipt.get('plan'))
    if receipt != expected or output != delivered or expected['plan']['request'] != question:
        raise ValueError(_ERROR)
    return receipt
