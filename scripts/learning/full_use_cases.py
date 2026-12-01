"""Complete, supplied use records and contrasts in action or audience."""
from dataclasses import dataclass
import json

from scripts.learning import repair_action_cases as cues, repair_sense_cases as sense
from scripts.learning import translation_term_cases as whole


FULL = ('依整則已確認的用途翻譯待譯欄名。保留能區別物件的具體用途和欄位種類。'
        '把整個欄名寫成自然英文名詞片語，不新增用途資料。只回 {"phrase":"英文名詞片語"}。\n')


@dataclass(frozen=True)
class ActionScene:
    name: str
    family: str
    subject: str
    subject_en: str
    prerequisites: str
    prerequisites_en: str
    required: tuple[str, str, str]


S = ActionScene
TRAIN = (
    S('map','printing','改版街區摺頁','the revised neighborhood leaflets','查核試印樣張色塊與折線','the proof color swatches and fold marks',('color','fold','leaflet')),
    S('card','printing','場務識別卡','the operations ID cards','查核打樣的卡號和安全標記','the proof card numbers and security marks',('number','security','card')),
    S('label','printing','紀念商品貼紙','the souvenir stickers','查核第一印次的批號與邊界','the first print run batch number and margins',('batch','margin','sticker')),
    S('pass','printing','市集出入通行證','the market passes','查核色票與出口標記','the color swatches and exit marks',('color','exit','pass')),
    S('format','audience','租屋巡查範本','the rental inspection templates','查核頁面順序與簽核欄','the page order and sign-off fields',('order','sign','template')),
    S('manual','audience','工作坊手冊','the workshop manuals','查核封面名稱與版本','the cover title and edition',('title','edition','manual')),
    S('font','audience','圖卡範例','the sample graphic cards','查核縮圖與嵌字','the thumbnails and embedded fonts',('thumbnail','font','card')),
    S('plan','audience','周末場館導覽','the weekend venue guide','查核日期與無障礙路線','the date and accessible route',('date','route','guide')),
)
HELD = (
    S('museum','printing','博物館導覽折冊','the museum guide booklets','查核首版印本的分頁順序與裁口','the page order and trim of the first print',('order','trim','(?:guide|booklet)')),
    S('festival','printing','電影節入場券','the film festival admission tickets','查核樣張票號與浮水印','the proof ticket numbers and watermark',('number','watermark','ticket')),
    S('venue','audience','學生活動出入口地圖','the student event access map','查核出入口代號與圖例','the entry and exit codes and legend',('code','legend','map')),
    S('sound','audience','語音展覽參考檔','the audio exhibition reference files','查核檔名與字幕順序','the filenames and subtitle order',('file.?name','subtitle','(?:exhibit|reference)')),
)


def use_record(row, selection):
    notes=json.loads(row['prompt'].rsplit('\n',1)[1])['用途紀錄']
    source=0 if row['wording']=='direct' else 1
    prompt=FULL+sense.encoded(待譯欄名=row['label']+row['field'],已確認用途紀錄=notes[source])
    return cues.new_prompt({**row,'kind':'record','id':'record/'+row['id']},selection,prompt)


def action_rows(scenes, group, selection):
    for scene in scenes:
        if scene.family=='printing':
            choices=(('print','批量印製'+scene.subject,'start bulk printing of '+scene.subject_en),
                     ('manufacture','大量製作'+scene.subject,'start mass production of '+scene.subject_en))
        else:
            choices=(('public','開放公眾下載'+scene.subject,'make '+scene.subject_en+' publicly available for download'),
                     ('staff','僅供員工下載'+scene.subject,'make '+scene.subject_en+' available only to staff for download'))
        for action,chinese,phrase in choices:
            for form in ('direct','reverse'):
                if form=='direct':
                    text=f'{scene.prerequisites}之後，才可{chinese}。'
                    expected=f'Check {scene.prerequisites_en} before you {phrase}.'
                else:
                    text=f'要{chinese}，須先{scene.prerequisites}。'
                    expected=f'{phrase[0].upper()+phrase[1:]} only after checking {scene.prerequisites_en}.'
                yield cues.new_prompt({'id':f'action/{group}/{scene.name}/{action}/{form}','kind':'action',
                   'group':group,'scene':scene.name,'action':action,'wording':form,'required':list(scene.required),
                   'expected':sense.encoded(translation=expected)},selection,whole.translation_prompt(text,[]))
