"""Separate choosing a confirmed use, quoting its decisive action, and translating it."""
import json

from assistant.local_worker import request_messages
from scripts.learning import repair_sense_cases as senses, translation_term_cases as whole


# These literals are drawn from the independent Chinese explanations, never the English answers.
CLUES = {
    'counter': ('領回暫存物，檯後有人受理', '在桌上拆箱盤點'),
    'compartment': ('隨身包留在獨立小格內', '陳列館藏而不提供寄存'),
    'tag': ('掛在胸前，供館員辨識身分', '取回物品時憑它兌領'),
    'case': ('墨墊裝進去防乾', '意見單投入一個窄口'),
    'fastener': ('在腰帶前面把兩端扣起來', '夾住多張單據'),
    'cover': ('套住濕長傘', '蓋在一件有琴鍵的樂器上，放置時防灰塵'),
    'cabinet': ('在前面接收修復委託物，和顧客逐件核對', '有數層抽屜，館員放入無須對外受理的索引卡'),
    'rack': ('讓單車車身固定', '鞋底懸空通風，晾乾後整排取下'),
    'tray': ('桌上分裝待發的零件，拿起便能整盤搬運', '沿屋簷接雨'),
    'stand': ('從下往上托住展示品', '插在底部，接上後重新充電'),
    'basket': ('提著商品走到結帳點', '排水孔上方先攔落葉'),
    'head': ('裝到手動鑽柄前端，旋轉後在木頭留下圓孔', '讓原本的水柱散成數股'),
    'seat': ('坐船時供乘客坐下', '用槽固定手電燈的圓柱柄'),
    'card': ('住客憑卡解鎖房門', '存包人的取件資料，離場時交回'),
    'window': ('人站在玻璃內側看山景', '劃給每人一段可報到時間，過時作廢'),
    'page': ('在瀏覽器查看名次', '逐項打勾及簽名後收回紙本'),
    'nozzle': ('裝在澆水壺前方，慢慢把水導向花盆', '接在吸塵管尾端，讓吸力集中'),
    'platter': ('收納裝卸下來的螺絲，表面有多格便於分類', '黑膠唱片平放其上，運轉時連同唱片一起轉動'),
    'instrument': ('收好提琴與琴弓，再整盒搬運', '專門收納六十一鍵電子鍵盤'),
    'desk': ('拿領物憑證給值班人員，由人員取還', '訪客在此報姓名，取得行程資訊及參觀憑證'),
}

EXTRACT = ('找出這個欄名在本公告已確定的用途，逐字擷取足以區分物件的具體行為或功能。'
           '只從適用的那則紀錄抄出同一段連續原字。另一份公告、撤回資料都不採用。'
           '只回 {"evidence":紀錄編號,"action":"原文片語"}，用途仍待確認時回 {"question":"具名詢問用途"}。\n')
RENDER = ('把這個欄名依已核對的具體用法翻成自然英文，保留物件及欄位種類。'
          '只回 {"phrase":"英文名詞片語"}。用途用於判斷詞義，不另外翻成說明。\n')


def new_prompt(row, selection, replacement):
    return {**row, 'prompt': replacement,
            'messages':request_messages({'schema':'local_inference_request_v1','selection':selection,'prompt':replacement})}


def extract(row, selection):
    notes = json.loads(row['prompt'].rsplit('\n', 1)[1])['用途紀錄']
    state = row['state']
    clue = CLUES[row['scene']][state] if state != 'missing' else None
    source = (1 if row['wording']=='direct' else 2) if clue else None
    if clue and clue not in notes[source-1]:
        raise ValueError('指定動作不在當次已核對的紀錄。')
    items = [{'編號':i,'原文':note} for i,note in enumerate(notes,1)]
    prompt = EXTRACT + senses.encoded(待譯欄位=row['label']+row['field'], 用途紀錄=items)
    reply = senses.encoded(evidence=source,action=clue) if clue else row['expected']
    return new_prompt({**row,'id':'extract/'+row['id'],'kind':'extract','notes':notes,
                       'source':source,'clue':clue,'expected':reply},selection,prompt)


def render_prompt(term, action):
    return RENDER + senses.encoded(待譯欄位=term, 本公告已核對行為=action)


def render(row, selection):
    clue = CLUES[row['scene']][row['state']]
    prompt = render_prompt(row['label']+row['field'],clue)
    return new_prompt({**row,'id':'render/'+row['id'],'kind':'render','clue':clue},selection,prompt)


def preservation(selection):
    examples = (
        ('確認封面色票之後，才能批量印製展場通行證。','Print the venue passes in batches only after checking the cover color swatch.'),
        ('先核對第二張地圖的圖例，再進行批量印製。','Check the legend on the second map before bulk printing.'),
        ('確認樣張背面流水號，才可批量印製折頁地圖。','Check the proof copy serial number on the back before batch printing the folded maps.'),
        ('領隊確認第一份急救卡的紅線之後，才可批量印製。','Start bulk printing only after the team leader checks the red line on the first first-aid card.'),
        ('校對完整議程與日期之後，才公開下載參加須知。','Make the participant instructions publicly available for download only after checking the full agenda and date.'),
        ('確認出入圖及替代文字後，才開放公眾下載。','Allow public downloads only after checking the access map and alternative text.'),
        ('逐件核對縮圖及款名後，才能公開下載版面範本。','Make the layout templates publicly available for download after checking each thumbnail and design name.'),
        ('先核對頁碼和授權範圍，再讓公眾下載導覽手冊。','Check the page numbers and license scope before making the visitor guides available for public download.'),
    )
    for index,(text,meaning) in enumerate(examples):
        yield new_prompt({'id':f'preserve/train/{index}','group':'train','kind':'preserve',
                          'expected':senses.encoded(translation=meaning)},selection,whole.translation_prompt(text,[]))
