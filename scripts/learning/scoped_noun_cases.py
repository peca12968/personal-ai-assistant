"""Synthetic contrasts between the names of nearby objects doing different jobs."""
from dataclasses import dataclass
import json

from assistant import access_translation, prose_revision
from assistant.local_worker import request_messages


@dataclass(frozen=True)
class ObjectName:
    zh: str
    en: str
    kind: str
    modifier: str


@dataclass(frozen=True)
class Scene:
    name: str
    objects: tuple[ObjectName, ObjectName]
    checks_zh: str
    checks_en: str
    checks: tuple[str, str]


O = ObjectName
TRAIN = (
    Scene('conference', (O('會議背包暫存格','the conference backpack lockers','locker','conference.*backpack'),
                         O('會議背包暫存台','the conference backpack storage counter','counter','conference.*backpack')),
          '背包標籤與領回時段','the backpack tag and pickup time slot',('backpack.*(?:tag|label)','(?:pickup|retrieval|collection|pick.up).*time')),
    Scene('aquatics', (O('泳池置物櫃','the pool lockers','locker','(?:pool|swim)'),
                       O('泳池毛巾寄放架','the pool towel rack','rack','towel')),
          '手環編號及歸還時間','the wristband number and return time',('wristband.*(?:number|id)','return.*time')),
    Scene('shop', (O('商場購物袋寄放格','the shopping bag storage compartments','locker','shopping.*bag'),
                   O('商場購物袋寄放櫃台','the shopping bag storage counter','counter','shopping.*bag')),
          '領物號碼及物件總數','the claim number and total number of items',('(?:claim|pickup|collection).*(?:number|id)','total.*(?:items|objects)')),
    Scene('shipping', (O('北區包裹暫存格','the north section parcel lockers','locker','(?:north.*parcel|parcel.*north)'),
                       O('北區包裹暫存架','the north section parcel storage rack','rack','(?:north.*parcel|parcel.*north)')),
          '包裹條碼與領取窗口','the parcel barcode and pickup window',('parcel.*barcode','(?:pickup|collection|pick.up).*(?:window|counter)')),
    Scene('theater', (O('劇場戲服借用櫃','the theater costume loan lockers','locker','costume'),
                      O('劇場戲服借還台','the theater costume checkout and return desk','loan','costume')),
          '借用證號與預計歸還日期','the loan card number and expected return date',('(?:loan|borrow).*(?:card|permit).*(?:number|id)','(?:expected|scheduled).*return.*date')),
    Scene('canteen', (O('員工餐盒分發櫃台','the staff lunchbox distribution counter','counter','(?:staff|employee).*lunch'),
                      O('員工餐盒回收箱','the staff lunchbox collection box','collection','(?:staff|employee).*lunch')),
          '餐盒批次編號與分發時間','the lunchbox batch number and distribution time',('lunch.*batch.*(?:id|number)','distribution.*time')),
    Scene('rental', (O('展場推車借還站','the exhibition cart checkout and return station','loan','cart|trolley'),
                     O('展場推車停放架','the exhibition cart parking rack','rack','cart|trolley')),
          '領用記錄編號及車輪狀況','the checkout record number and wheel condition',('(?:checkout|issue|loan).*record.*(?:number|id)','wheel.*condition')),
    Scene('glassware', (O('清潔玻璃瓶暫放架','the clean glass bottle storage rack','rack','clean.*glass.*bottle'),
                        O('清潔玻璃瓶回收箱','the clean glass bottle collection box','collection','clean.*glass.*bottle')),
          '瓶身標籤與清點時間','the bottle label and count time',('bottle.*label','(?:count|inventory).*time')),
    Scene('building', (O('訪客門卡領取櫃台','the visitor access card pickup desk','counter','visitor.*(?:access|key|door).*card'),
                       O('訪客門卡歸還盒','the visitor access card return box','collection','visitor.*(?:access|key|door).*card')),
          '訪客姓名與門卡編號','the visitor name and access card number',('visitor.*name','(?:access|key|door).*card.*(?:number|id)')),
    Scene('library', (O('北館書袋借還處','the north library book bag checkout and return desk','loan','(?:north.*book.*bag|book.*bag.*north)'),
                      O('北館書袋暫放格','the north library book bag storage compartments','locker','(?:north.*book.*bag|book.*bag.*north)')),
          '借還紀錄與書袋上的標號','the loan and return record and the book bag ID',('(?:loan|checkout).*return.*record','book.*bag.*(?:id|number)')),
    Scene('camp', (O('營地睡袋置放架','the campsite sleeping bag rack','rack','sleeping.*bag'),
                   O('營地睡袋借用櫃','the campsite sleeping bag loan lockers','locker','sleeping.*bag')),
          '睡袋尺寸標記及預約時段','the sleeping bag size marking and reserved time slot',('sleeping.*bag.*size','(?:reserved|booking|reservation).*time')),
    Scene('repair', (O('維修工單繳回箱','the repair work order return box','collection','repair.*(?:work|job|service).*order'),
                     O('維修工單查領櫃台','the repair work order pickup desk','counter','repair.*(?:work|job|service).*order')),
          '工單序號及收件員簽名','the work order serial number and receiving clerk signature',('work.*order.*(?:serial|number)','(?:receiv|intake).*signat')),
    Scene('rehearsal', (O('排練室譜架借還點','the rehearsal room music stand checkout and return point','loan','music.*stand'),
                        O('排練室譜架停放架','the rehearsal room music stand parking rack','rack','music.*stand')),
          '物品編號和原定歸還時段','the item ID and originally scheduled return time slot',('item.*(?:id|number)','(?:original|scheduled).*return.*time')),
    Scene('market', (O('市集提袋回收盒','the market tote bag collection box','collection','(?:tote|shopping).*bag'),
                     O('市集提袋置物格','the market tote bag storage cubbies','locker','(?:tote|shopping).*bag')),
          '攤位代號與領取日期','the stall code and pickup date',('(?:stall|booth).*(?:code|id|number)','(?:pickup|collect|claim).*date')),
)

HELD = (
    Scene('hiking', (O('步道背囊寄物格','the trail backpack lockers','locker','backpack|rucksack'),
                     O('步道背囊寄物櫃台','the trail backpack storage desk','counter','backpack|rucksack')),
          '存放牌號及可領時間','the storage tag number and available pickup time',('(?:storage|claim).*tag.*(?:id|number)','(?:available|allowed).*(?:pickup|retrieval|collection).*time|(?:pickup|collection).*time.*availab')),
    Scene('planetarium', (O('星象館耳機存取架','the planetarium headphone storage rack','rack','headphone|headset'),
                          O('星象館耳機歸還盒','the planetarium headphone return box','collection','headphone|headset')),
          '耳機標籤和場次編號','the headphone label and session number',('(?:headphone|headset).*(?:label|tag)','(?:show|session|screening).*(?:number|id)')),
    Scene('harbor', (O('碼頭救生衣借還點','the pier life jacket checkout and return station','loan','(?:life|flotation).*(?:jacket|vest)'),
                     O('碼頭救生衣存放格','the pier life jacket storage compartments','locker','(?:life|flotation).*(?:jacket|vest)')),
          '救生衣尺寸與借用者識別號','the life jacket size and borrower ID',('(?:life|flotation).*(?:jacket|vest).*size','(?:borrower|user|renter).*(?:id|number)')),
    Scene('archive', (O('修復樣本暫存格','the restoration sample storage compartments','locker','(?:repair|restoration|conservation).*?(?:sample|specimen)|(?:sample|specimen).*?(?:repair|restoration|conservation)'),
                      O('修復樣本收件櫃台','the restoration sample intake desk','counter','(?:repair|restoration|conservation).*?(?:sample|specimen)|(?:sample|specimen).*?(?:repair|restoration|conservation)')),
          '封籤編號及原始入庫日期','the seal number and original storage intake date',('(?:seal|tag).*(?:id|number)','original.*(?:storage|intake|stock|receipt).*date')),
    Scene('ink', (O('陶藝印章借還站','the pottery stamp checkout and return station','loan','(?:pottery|ceramic).*stamp'),
                  O('陶藝印章收回盒','the pottery stamp return box','collection','(?:pottery|ceramic).*stamp')),
          '印章款號與最後歸還期限','the stamp model number and final return deadline',('stamp.*(?:model|design|style).*(?:code|number|id)','(?:return).*deadline|deadline.*return')),
    Scene('flora', (O('植物標本晾放架','the plant specimen drying rack','rack','(?:plant|botanical).*?(?:sample|specimen)'),
                    O('植物標本暫存格','the plant specimen storage cubbies','locker','(?:plant|botanical).*?(?:sample|specimen)')),
          '標本採集日期與封套號碼','the specimen collection date and sleeve number',('(?:specimen|sample).*collect.*date','(?:sleeve|envelope|cover).*(?:number|id)')),
    Scene('bike', (O('單車工具借還處','the bicycle tool checkout and return station','loan','(?:bicycle|bike|cycling).*tool'),
                   O('單車工具取用櫃台','the bicycle tool pickup counter','counter','(?:bicycle|bike|cycling).*tool')),
          '工具組別和借出時間','the tool set category and checkout time',('tool.*(?:set|kit|group|category)','(?:checkout|loan|issue|lend).*time')),
    Scene('staging', (O('上台道具取用架','the stage prop pickup rack','rack','(?:stage|performance).*prop'),
                      O('上台道具歸還箱','the stage prop return box','collection','(?:stage|performance).*prop')),
          '道具標籤與上台順序','the prop label and stage entrance order',('prop.*(?:label|tag)','(?:stage|entrance|appearance).*(?:order|sequence)|(?:order|sequence).*stage')),
)

KNOWN = (
    Scene('night', (O('夜間寄物格','the night lockers','locker','night|overnight'),
                    O('寄物櫃台','the baggage storage counter','counter','luggage|baggage|bag|storage')),
          '腕帶號碼與取物時間','the wristband number and pickup time',('wristband.*(?:number|id)','(?:pickup|pick.up|retrieval|collection).*time')),
    Scene('prior-jade', (O('玉石樣品暫存格','the jade sample storage compartments','locker','(?:jade|stone).*?(?:sample|specimen)'),
                         O('玉石樣品暫存架','the jade sample storage rack','rack','(?:jade|stone).*?(?:sample|specimen)')),
          '封條編號與盤點日期','the seal number and inventory date',('seal.*(?:number|id)','inventory.*date')),
)

KINDS = {
    'locker': r'\blockers?\b|\b(?:storage )?(?:compartments?|cubbies|cubby)\b',
    'counter': r'\b(?:desks?|counters?)\b',
    'rack': r'\b(?:racks?|shelves|shelf|stands?)\b',
    'collection': r'(?=.*\b(?:return|collection|retrieval|recycling)\b)(?=.*\b(?:boxes|box|bins?|containers?)\b)',
    'loan': r'(?=.*\b(?:lend\w*|borrow\w*|loan|check.?out|pick.?up)\b)(?=.*\breturn\w*\b)(?=.*\b(?:stations?|desks?|points?|counters?|areas?)\b)',
}


def encoded(**fields):
    return json.dumps(fields, ensure_ascii=False, separators=(',', ':'))


def make_row(selection, **fields):
    messages = request_messages({'schema': 'local_inference_request_v1', 'selection': selection,
                                 'prompt': fields['prompt']})
    return {**fields, 'messages': messages}


def phrase_prompt(subject, checks, wording):
    if wording == 'direct':
        source = f'核對{checks}後，才可依本次定案開放{subject}。'
    else:
        source = f'需核對{checks}，才能按本次定案處理{subject}。'
    revision = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, 'synthetic.txt', 1,
                                        source, (0, len(source)),
                                        [{'補充': f'{subject}已正式定案開放實際使用。'}], [])
    direct = revision.prompt()
    if wording == 'direct':
        return direct
    guide, raw = direct.rsplit('\n', 1)
    fields = json.loads(raw)
    fields['原句供判斷用途'] = source
    return guide + '原句只供辨認物件用途，英文仍只填所列片語。\n' + encoded(**fields)


def rows(scenes, group, selection):
    for scene in scenes:
        for index, obj in enumerate(scene.objects):
            other = scene.objects[1-index]
            for wording in ('direct', 'context'):
                yield make_row(selection, id=f'{group}/{scene.name}/{index}/{wording}', group=group,
                               scene=scene.name, wording=wording, zh=obj.zh, kind=obj.kind, other=other.kind,
                               modifier=obj.modifier, checks=list(scene.checks),
                               prompt=phrase_prompt(obj.zh, scene.checks_zh, wording),
                               expected=encoded(**{access_translation.TERMS: {'subject': obj.en, 'checks': scene.checks_en}}))
