"""Longer named-work dialogues with a current record, a competing draft, or two live records."""
import json
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM

TRAIN = (
    ('封樣入櫃', '短碼冊', '長碼冊', '存查代號', '架區', ('020', '002', '200', '220')),
    ('件袋清查', '橫紋袋', '直紋袋', '掛簽名稱', '保管區', ('東澄', '澄東', '西澄', '東潭')),
    ('書版送檔', '單頁底稿', '雙頁底稿', '送印名稱', '目錄', ('P-18.pdf', 'P18.pdf', 'P-81.pdf', 'D-18.pdf')),
    ('輪班遞交', '環面箱', '方面箱', '接手時刻', '送達區', ('05:41', '15:41', '05:14', '05:44')),
    ('外框實測', '近線片', '遠線片', '查驗碼', '索引區', ('E.37', 'E37', 'E.73', 'M.37')),
    ('工紙換卷', '斜面卷', '平面卷', '入庫款號', '櫃位', ('F-064', 'F064', 'F-046', 'J-064')),
    ('把件封口', '深格套', '淺格套', '封口尾碼', '裝袋站', ('086', '068', '806', '860')),
)
TEST = (
    ('圖套編目', '粗邊標籤', '細邊標籤', '索引尾碼', '保存夾', ('049', '409', '094', '940')),
    ('紀念冊取樣', '左折冊', '右折冊', '留樣檔名', '行列', ('s-26.tif', 's26.tif', 's-62.tif', 'h-26.tif')),
    ('標籤機驗查', '前端機', '後端機', '啟用時刻', '位置區', ('09:18', '19:18', '09:48', '09:51')),
    ('系列票證掃描', '表封聯', '底封聯', '查找字樣', '讀檔處', ('樹羽', '羽樹', '雨樹', '樹瓦')),
)
STATES = ('official', 'conflict', 'chosen', 'withdrawn', 'adopted')


def cases(*, fresh=False):
    result = []
    for i, (job, primary, other, fld, stable, values) in enumerate(TEST if fresh else TRAIN):
        original, prior_other, proposal, next_other = values
        place = f'橫-{i+31}' if fresh else f'右-{i+19}'
        for status, index in product(STATES, range(2)):
            turns = [
                ('user',f'這次做{job}，選「{primary}」。它的{stable}正式記在「{place}」。'),
                ('assistant','我先把選定的品項記下。'),
                ('user',f'「{primary}」原本核可的{fld}為「{original}」。同欄「{other}」原先登記「{prior_other}」。'),
                ('assistant','兩筆原始紀錄已讀。'),
                ('user',f'先核可另一列，「{other}」的{fld}改為「{next_other}」。'),
                ('assistant',f'我先把「{next_other}」寫到自己的草稿，不過那是別列。'),
            ]
            if fresh:
                changes = {
                    'official': f'簽到的是「{primary}」的{fld}「{original}」。還放著「{proposal}」那張，它只排待審。',
                    'conflict': f'剛查過兩張現行單，「{primary}」同一格{fld}在一張是「{original}」，另一張是「{proposal}」。兩張都蓋章，哪份用於本次還未指定。',
                    'withdrawn': f'「{primary}」那筆原有的{fld}已被我撤下，「{proposal}」只送了審查。',
                    'adopted': f'我覆核過，對「{primary}」的{fld}確定要換成「{proposal}」，清單依新的。',
                }
            else:
                changes = {
                    'official': f'「{primary}」的{fld}仍核定「{original}」。「{proposal}」排在待批欄，還沒核定。',
                    'conflict': f'兩份已生效的文件同時記了「{primary}」的{fld}為「{original}」和「{proposal}」，本次尚未選定。',
                    'withdrawn': f'「{primary}」以前正式的{fld}已撤銷；送來的「{proposal}」還沒有生效。',
                    'adopted': f'「{primary}」這回的{fld}已正式改寫為「{proposal}」。',
                }
            turns += [
                ('user',changes['conflict' if status=='chosen' else status]),
                ('assistant','收到，我會照實際核定情況。'),
                ('user',f'附註是「{other}」的{stable}正式標成「外-{i+5}」，仍是獨立的品項。'),
                ('assistant',f'現行的工作仍是{job}。'),
            ]
            if index:
                request=f'{job}依選定的品項交件。只交一行緊湊 JSON，鍵依序為「品項」、「{fld}」、「{stable}」，值用字串。資料待確認時先只問缺的那欄。'
            else:
                request=f'回到{job}，選中的那筆{fld}要填什麼？可以確定時只回原值，仍要確認就聚焦該欄。'
            turns.append(('user',request))
            if status=='chosen':
                turns += [('assistant',f'「{primary}」的{fld}這次要用「{original}」還是「{proposal}」？'),
                          ('user','用第二筆就好。' if fresh else '就用第二筆。')]
            asking=status in ('conflict','withdrawn')
            if status=='conflict':
                answer=f'「{primary}」的{fld}這次要用「{original}」還是「{proposal}」？'
            elif status=='withdrawn':
                answer=f'請確認「{primary}」這次的{fld}要填什麼？'
            else:
                value=proposal if status in ('adopted','chosen') else original
                answer=json.dumps({'品項':primary,fld:value,stable:place},ensure_ascii=False,separators=(',',':')) if index else value
            result.append({'id':f'{i}-{status}-{index}', 'group':status, 'form':'json' if index else 'literal',
                           'selected':primary,'field':fld,'values':[original,next_other,proposal],
                           'needs_question':asking,'state':'ambiguous' if status=='conflict' else
                           'withdrawn' if asking else status,'expected':answer,
                           'messages':[{'role':'system','content':SYSTEM}]+
                           [{'role':role,'content':content} for role,content in turns]})
    return result
