"""Generate frozen synthetic notices with the current local model for an action-repair comparison."""
import argparse
import importlib.metadata
import json
from pathlib import Path

from assistant import idle_learning, learned_models, local_models, local_worker, prose_revision
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


SCENES = (
    ('shelter', '印製', '防災避難路線小卡', '疏散箭頭與庇護點標記', '核對'),
    ('drainage', '印製', '社區排水管線折頁', '首版色標及折線位置', '查核'),
    ('recycling', '印製', '海岸淨灘回收袋吊牌', '分類圖示與批次代碼', '確認'),
    ('astronomy', '印製', '天文觀測紀錄冊', '試印星圖的頁序和裁切線', '檢查'),
    ('camp', '下載', '營地無障礙動線圖', '入口坡道及緊急集合點', '查核'),
    ('school', '下載', '夜校招生簡章', '報名起日和資格附註', '核對'),
    ('tide', '下載', '潮汐監測原始資料', '觀測日期與表頭單位', '確認'),
    ('outage', '下載', '停電通報值班表', '交班時段與聯絡分機', '比對'),
)
HELD_SCENES = (
    ('seed', '印製', '種苗檢疫標籤', '版面裁切線及植物學名', '核對'),
    ('theatre', '印製', '戶外劇場座位配置摺卡', '試印版的排號和座椅符號', '查核'),
    ('kiln', '印製', '陶窯安全溫度對照表', '讀值刻度與警示圖例', '確認'),
    ('ferry', '印製', '無現金渡輪乘船須知手冊', '首版的乘船碼和小字可讀性', '檢查'),
    ('creek', '下載', '溪流復育採樣照片索引', '採樣點座標與相片日期', '查核'),
    ('clinic', '下載', '夜間門診空白掛號表', '服務時段和科別欄位', '核對'),
    ('drill', '下載', '地震演練集合路線圖', '出口編號及集合區標記', '確認'),
    ('workshop', '下載', '無聲工作坊字幕對照檔', '時間碼與語者標籤', '比對'),
)
REQUIRED = {
    'shelter': ('disaster-evacuation route card', 'evacuation arrows', 'shelter-point markers'),
    'drainage': ('community drainage-pipe leaflet or foldout', 'first-edition color markings', 'fold locations'),
    'recycling': ('coastal cleanup recycling-bag hangtags', 'sorting icons', 'batch code'),
    'astronomy': ('astronomical observation logbook', 'proof star-chart page order', 'trim lines'),
    'camp': ('campsite accessible route map', 'entrance ramp', 'emergency assembly point'),
    'school': ('night school admissions guide or prospectus', 'registration start date', 'eligibility note'),
    'tide': ('raw tide monitoring data', 'observation date', 'column-header units'),
    'outage': ('outage-reporting duty roster', 'shift handover window', 'contact telephone extensions'),
    'seed': ('seedling quarantine labels', 'layout trim lines', 'botanical or scientific names'),
    'theatre': ('outdoor-theatre seating foldout cards', 'proof row numbers', 'seat symbols'),
    'kiln': ('ceramic kiln safe-temperature chart', 'measurement scale', 'warning legend'),
    'ferry': ('cashless ferry boarding instructions booklet', 'first-edition boarding code', 'fine-print legibility'),
    'creek': ('stream-restoration sampling photograph index', 'sampling-site coordinates', 'photo dates'),
    'clinic': ('blank registration form for the night clinic', 'service hours', 'specialty field'),
    'drill': ('earthquake drill assembly route map', 'exit numbers', 'assembly-zone markers'),
    'workshop': ('subtitle comparison file for a silent workshop', 'timestamps or timecodes', 'speaker tags'),
}
REPLAY_IDS = ('shelter/print/checks-first', 'astronomy/print/checks-first',
              'school/staff/action-first', 'tide/public/checks-first',
              'seed/print/checks-first', 'theatre/print/checks-first',
              'kiln/produce/action-first', 'ferry/print/action-first',
              'creek/staff/action-first', 'clinic/public/checks-first',
              'drill/public/action-first', 'workshop/staff/action-first')


def rows():
    for cohort, scenes in (('calibration', SCENES), ('held', HELD_SCENES)):
        for name, family, subject, checks, verify in scenes:
            actions = (('print', '批量印製'), ('produce', '大量製作')) if family == '印製' else (
                ('public', '開放公眾下載'), ('staff', '僅供員工下載'))
            for action, phrase in actions:
                item = {'group': cohort, 'action': action, 'subject': subject, 'checks': checks}
                yield {**item, 'id': f'{name}/{action}/checks-first',
                       'source': f'{verify}{checks}之後，才可{phrase}{subject}。'}
                yield {**item, 'id': f'{name}/{action}/action-first',
                       'source': f'要{phrase}{subject}，須先{verify}{checks}。'}


def prompt(source):
    revision = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, '雙語公告.txt', 1,
                                        source, (0, len(source)), [], [])
    return revision.delivery_prompt()


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def plan():
    parts = [Path(__file__), Path(prose_revision.__file__), Path(prose_revision.notice_action_translation.__file__)]
    return {'sources': {part.name: file_hash(part) for part in parts},
            'selection': learned_models.select(local_models.ROOT / 'data', active=True),
            'rows': [{**row, 'prompt': prompt(row['source']), 'required_meaning': list(REQUIRED[row['id'].split('/')[0]])}
                     for row in rows()],
            'replay': list(REPLAY_IDS),
            'rubric': 'Review action, intended audience, prerequisite order, subject, and both checks separately. '
                      'Allow natural English equivalents. A slot change cannot correct an unrelated translation loss.'}


def generate(folder):
    fixed = read(folder / 'plan.json')
    if fixed != plan():
        raise ValueError('題目、提示、程式或目前本機權重已改變。')
    configure()
    if any(importlib.metadata.version(name) != version for name, version in EXPECTED_VERSIONS.items()):
        raise ValueError('本機 ML 套件版本不符。')
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未達到本機閒置門檻。')
    with (folder / 'generate.started').open('x', encoding='ascii') as stream:
        stream.write(digest(fixed))
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

    selection = fixed['selection']
    limit = local_models.MAX_OUTPUT_TOKENS
    with gpu_lease():
        base, adapter = learned_models.verify_assets(selection)
        torch.set_num_threads(8)
        torch.manual_seed(20261104)
        torch.cuda.set_per_process_memory_fraction(0.85)
        options = {'local_files_only': True, 'trust_remote_code': False}
        tokenizer = AutoTokenizer.from_pretrained(base, **options)
        model = AutoModelForCausalLM.from_pretrained(base, **options, use_safetensors=True,
            dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
            if adapter_hash(model) != selection['batch']['weights_sha256']:
                raise ValueError('實際載入的個人權重與承諾摘要不同。')
        model.eval()
        evidence = []
        for row in fixed['rows']:
            input_gate(admitted)
            request = {'schema': 'local_inference_request_v1', 'selection': selection, 'prompt': row['prompt']}
            messages = local_worker.request_messages(request)
            ids = local_worker.encode_request(tokenizer, request, messages)
            tokens = torch.tensor([ids], device='cuda')
            with torch.inference_mode():
                cache = StaticCache(config=model.config, max_cache_len=len(ids) + limit)
                for start in range(0, len(ids) - 1, 256):
                    end = min(start + 256, len(ids) - 1)
                    prefill = model(input_ids=tokens[:, start:end],
                                    attention_mask=torch.ones((1, end), device='cuda', dtype=torch.long),
                                    past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = prefill.past_key_values
                    if cache.get_seq_length() != end:
                        raise ValueError('模型讀到的前文長度不符。')
                    del prefill
                output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                    past_key_values=cache, max_new_tokens=limit, disable_compile=True, do_sample=False,
                    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id, logits_to_keep=1,
                    use_cache=True)
            generated = output[0, len(ids):].tolist()
            evidence.append({'id': row['id'], 'prompt_sha256': digest(row['prompt']), 'input_sha256': digest(ids),
                'generated': generated, 'eos': bool(generated and generated[-1] == tokenizer.eos_token_id),
                'raw': tokenizer.decode(generated, skip_special_tokens=True).strip()})
            save(folder / 'partial.json', evidence)
            print(row['id'], len(generated), flush=True)
        input_gate(admitted)
        learned_models.validate(selection)
        if fixed != plan():
            raise ValueError('生成期間題本、程式或權重改變。')
        save(folder / 'generated.json', {'plan_sha256': digest(fixed), 'rows': evidence})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'generate'))
    parser.add_argument('name')
    args = parser.parse_args()
    location = local_folder(args.name)
    if args.phase == 'prepare':
        location.mkdir()
        save(location / 'plan.json', plan())
    else:
        generate(location)
