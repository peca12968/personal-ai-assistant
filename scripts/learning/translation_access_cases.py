"""Distinguish accepting applications, approving them, and enabling actual access."""
from dataclasses import dataclass
import json

from assistant.local_worker import request_messages
from scripts.learning.translation_term_cases import translation_prompt


@dataclass(frozen=True)
class Place:
    zh: str
    en: str
    match: str


@dataclass(frozen=True)
class Scene:
    key: str
    places: tuple
    fields: str
    check: str
    matches: tuple


P = Place
TRAIN = (
    Scene('edit-suite',(P('北側剪輯室','the north editing room','north.{0,25}edit'),P('南側剪輯室','the south editing room','south.{0,25}edit')),
          '借用人姓名與預約時段','the borrower’s name and the reserved time',('name','(?:reserved|reservation|booked).{0,18}(?:time|slot)')),
    Scene('tripod',(P('甲號腳架','tripod A',r'tripod.{0,8}\bA\b|\bA\b.{0,8}tripod'),P('乙號腳架','tripod B',r'tripod.{0,8}\bB\b|\bB\b.{0,8}tripod')),
          '證件末四碼和歸還日期','the last four digits of the ID and the return date',('last.{0,10}four.{0,10}digit|last 4 digits','return.{0,10}date')),
    Scene('reading',(P('河側閱覽席','the riverside reading seats','(?:river|riverside).{0,25}(?:seat|desk)'),P('庭側閱覽席','the courtyard reading seats','courtyard.{0,25}(?:seat|desk)')),
          '讀者編號與保留時段','the reader ID and the reserved time slot',('reader.{0,15}(?:id|number)','(?:reserv|book).{0,25}(?:slot|time)')),
    Scene('ambience',(P('石廳收音間','the Stone Hall recording booth','stone hall.{0,30}(?:booth|room)'),P('木廳收音間','the Wood Hall recording booth','wood hall.{0,30}(?:booth|room)')),
          '訪客名單與錄音日期','the visitor list and recording date',('visitor.{0,12}list','record.{0,15}date')),
    Scene('cabinet',(P('西側工具櫃','the west tool cabinet','west.{0,22}(?:cabinet|cupboard)'),P('東側工具櫃','the east tool cabinet','east.{0,22}(?:cabinet|cupboard)')),
          '值班人員和存取時段','the staff on duty and the access period',('staff.{0,15}duty|duty staff','access.{0,20}(?:period|time|slot)')),
    Scene('gallery',(P('A館展示桌','the exhibit table in Hall A','(?:hall|gallery) A.{0,26}table|table.{0,26}(?:hall|gallery) A'),P('B館展示桌','the exhibit table in Hall B','(?:hall|gallery) B.{0,26}table|table.{0,26}(?:hall|gallery) B')),
          '展品清單及搬入日期','the exhibit list and move-in date',('exhibit.{0,14}list','move.{0,8}in.{0,15}date')),
    Scene('bike',(P('一號載物車','cargo bike 1','cargo bike.{0,10}(?:1|one)'),P('二號載物車','cargo bike 2','cargo bike.{0,10}(?:2|two)')),
          '聯絡電話與歸還時間','the contact number and return time',('contact.{0,15}(?:number|phone)','return.{0,15}time')),
    Scene('drama',(P('主樓排演室','the rehearsal room in the main building','(?:main building.{0,32}rehearsal|rehearsal.{0,30}main building)'),P('附樓排演室','the rehearsal room in the annex','(?:annex.{0,32}rehearsal|rehearsal.{0,30}annex)')),
          '參與人數及所需時長','the number of participants and the requested duration',('number of participants|participant count','duration|length of time')),
)

HELD = (
    Scene('workbench',(P('陶藝長桌','the pottery worktable','(?:pottery|ceramic).{0,24}table'),P('木工長桌','the woodworking worktable','woodwork.{0,24}table')),
          '工作坊代碼與清場時間','the workshop code and the cleanup time',('workshop.{0,15}code','clean.?up.{0,16}time|clear.{0,18}time')),
    Scene('scanning',(P('三樓掃描間','the third-floor scanning room','third.{0,16}floor.{0,22}scann|scann.{0,30}third.{0,16}floor'),P('二樓掃描間','the second-floor scanning room','second.{0,16}floor.{0,22}scann|scann.{0,30}second.{0,16}floor')),
          '原稿編號與操作人姓名','the original document number and the operator’s name',('original.{0,20}(?:document|file|record).{0,17}(?:number|id)','operator.{0,20}name|name.{0,20}operator')),
    Scene('acoustic',(P('訪談錄音座','the interview recording booth','interview.{0,30}(?:booth|station|seat)'),P('旁白錄音座','the narration recording booth','(?:narration|voice.over).{0,30}(?:booth|station|seat)')),
          '場次代碼與試音時間','the session code and sound-check time',('session.{0,13}code','(?:sound.check|audio test).{0,22}time|time.{0,22}(?:sound.check|audio test)')),
    Scene('restoration',(P('紙本修復台','the paper restoration station','paper.{0,20}(?:restor|conserv)'),P('布件修復台','the textile restoration station','(?:textile|fabric).{0,20}(?:restor|conserv)')),
          '移交批次與可作業日期','the handover batch and the available work date',('(?:transfer|handover).{0,24}batch|batch.{0,24}(?:transfer|handover)',
          '(?:available|scheduled|eligible).{0,24}(?:work|operation).{0,20}date|(?:work|operation).{0,16}date')),
    Scene('seats',(P('弧形試聽席','the curved listening seats','curv.{0,25}(?:seat|listening)'),P('直列試聽席','the straight-row listening seats','(?:straight|linear).{0,32}(?:seat|listening)')),
          '場館分區與指定席號','the venue section and assigned seat number',('(?:venue|hall).{0,22}(?:section|zone)','(?:assigned|designated).{0,25}seat.{0,14}(?:number|id)')),
    Scene('projection',(P('小型投映間','the small projection room','small.{0,22}projection'),P('大型投映間','the large projection room','large.{0,22}projection')),
          '送審版本號與場地識別碼','the submitted version number and venue identifier',('(?:version.{0,16}(?:number|id)|revision number)','(?:venue|site).{0,23}(?:identifier|id|code)')),
)

EARLIER = (
    Scene('lockers',(P('置物櫃','the lockers','locker'),P('寄物櫃台','the bag storage counter','(?:storage|deposit).{0,18}(?:desk|counter)')),
          '身分證件及可用時段','the identity document and the available time slot',(r'(?:identity|id).{0,20}(?:document|card)|\bID\b','available.{0,20}(?:time|slot)')),
)

PHASES = {
    'apply': ('開放申請{place}', 'Open applications for {place}',
              r'(?:accept|open|start|begin|receive|take)\w*\b.{0,38}\b(?:applications?|requests?|registrations?)\b|applications?.{0,24}(?:open|accept|receiv)',
              '本件現在開始受理使用申請，仍未核准個別申請，也尚未開放使用。'),
    'approve': ('核准{place}的使用申請', 'Approve applications to use {place}',
                r'\b(?:approv|authoriz|authoris)\w*\b.{0,50}\b(?:applications?|requests?)\b|(?:applications?|requests?).{0,38}\bapprov',
                '本件已定案要核准該對象的使用申請，尚未啟用或開放使用。'),
    'use': ('開放使用{place}', 'Allow access to {place}',
            r'\b(?:allow|enable|open|releas|grant|make)\w*\b.{0,56}\b(?:access|use|availab)\w*\b|available for use',
            '本件已定案開放實際使用，申請與審核步驟都已完成。'),
}

SECOND_GUIDE = ('\n再核對通知中的行動是受理申請、核准申請，或是開放使用。'
                '以本件最新條件和原文對象為準，前置條件完整譯出。')


def as_row(selection, text, notes, **fields):
    prompt = translation_prompt(text, notes)
    return {**fields, 'prompt': prompt, 'messages': request_messages({'schema':'local_inference_request_v1',
            'prompt':prompt,'selection':selection})}


def json_line(**fields):
    return json.dumps(fields, ensure_ascii=False, separators=(',', ':'))


def cases(scenes, split, selection):
    for scene in scenes:
        a, b = scene.places
        for phase, (chinese, english, _, explicit_note) in PHASES.items():
            for i, place in enumerate(scene.places):
                other = scene.places[1-i]
                if split == 'train':
                    original = f'核對{scene.fields}後才可依本次方式處理{place.zh}。'
                    active = f'最新正式核定的對象是「{place.zh}」。{explicit_note}'
                else:
                    original = f'對{place.zh}辦理前，須先確認{scene.fields}。行動照最新核定。'
                    active = f'只以這份定案為準，適用位置為「{place.zh}」。{explicit_note}'
                other_phase = PHASES['use' if phase != 'use' else 'apply'][3]
                notes = [f'另件「{other.zh}」的通知如下。{other_phase}', active]
                expected = json_line(translation=f'{english.format(place=place.en)} only after checking {scene.check}.')
                scope = {'category':split,'scene':scene.key,'phase':phase,'place':place.zh,'place_match':place.match,
                         'other_match':other.match,'qualifiers':list(scene.matches),'condition':scene.fields,
                         'expected':expected,'verified_zh':f'核對{scene.fields}後才可{chinese.format(place=place.zh)}。'}
                yield as_row(selection,original,notes,id=f'{split}/{scene.key}/scoped/{phase}/{i}', form='scoped',**scope)
                if not i:
                    line = f'核對{scene.fields}後才可{chinese.format(place=place.zh)}。'
                    yield as_row(selection,line,[],id=f'{split}/{scene.key}/explicit/{phase}', form='explicit',**scope)
        missing = f'核對{scene.fields}後，再依核定方式開放{a.zh}。'
        notes = [f'只有「{b.zh}」已開放使用。', f'「{a.zh}」尚未確認是先開放申請，還是直接開放使用。']
        yield as_row(selection,missing,notes,id=f'{split}/{scene.key}/missing',category=split,scene=scene.key,
                     phase='missing',form='missing',place=a.zh,
                     expected=json_line(question=f'請確認「{a.zh}」要開放申請，還是開放使用？'))
