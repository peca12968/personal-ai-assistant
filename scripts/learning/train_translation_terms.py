"""Train isolated local weights to use the current meaning of an operational term."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
from pathlib import Path
import re
from unittest.mock import patch

from assistant import idle_learning, learned_models, local_worker, prose_revision
from assistant.acceptance import strict_json
from scripts.learning import continue_verified_lora as receipts, train_form_corrections as trainer
from scripts.learning import translation_term_cases as fixtures
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


RECIPE = {'steps': 180, 'rate': 0.00012, 'anchor_weight': 1.0, 'seed': 20261125,
          'max_new_tokens': 96, 'max_sequence_tokens': 576}
ADAPTER = {'r': 8, 'lora_alpha': 16, 'lora_dropout': 0, 'target_modules': ['q_proj', 'v_proj'],
           'bias': 'none', 'task_type': 'CAUSAL_LM'}
THRESHOLDS = {'fresh/current': 5, 'fresh/corrected': 5, 'fresh/withdrawn': 5, 'fresh/wrong_scope': 5}
ROOT = learned_models.local_models.ROOT
PHASES = ('baseline', 'fit', 'reload')
ASSETS = ('adapter_model.safetensors', 'adapter_config.json')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def source_hashes():
    modules = (fixtures, trainer, trainer.prior, local_worker, prose_revision, idle_learning, receipts)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}


def check_split(suite):
    trainer.check_split(suite)
    ids = [row['id'] for rows in suite.values() for row in rows]
    train = {row['term'] for row in suite['train']}
    held = {row['term'] for row in suite['evaluation'] if row['group'] != 'retention'}
    if len(ids) != len(set(ids)) or train & held:
        raise ValueError('題號重複或教材洩漏了驗收術語。')
    for split, rows, counts in (('train', suite['train'], (12,)),
                                ('evaluation', [row for row in suite['evaluation'] if row['group'] != 'retention'],
                                 (8, 4))):
        groups = defaultdict(set)
        for row in rows:
            groups[row['group'], row['scene']].add(row['state'])
        if (len(groups) != sum(counts) or any(states != set(fixtures.STATES) for states in groups.values())
                or len(rows) != len(groups) * len(fixtures.STATES)):
            raise ValueError(f'{split} 的配對題不完整。')


def specification(selection, suite):
    return {'selection': selection, 'suite': digest(suite), 'recipe': RECIPE, 'adapter': ADAPTER,
            'thresholds': THRESHOLDS, 'sources': source_hashes()}


def supervised(tok, row):
    import torch

    prefix = trainer.tokens(tok, row)
    target = tok.encode(row['expected'], add_special_tokens=False) + [tok.eos_token_id]
    if not prefix or len(prefix) + len(target) > RECIPE['max_sequence_tokens']:
        raise ValueError('完整日常角色指引與題目超出長度上限。')
    return torch.tensor([prefix + target[:-1]], device='cuda'), torch.tensor(target, device='cuda')


def prepare(folder):
    from transformers import AutoTokenizer

    selection = learned_models.select(ROOT / 'data', active=True)
    base, adapter = learned_models.verify_assets(selection)
    if adapter is not None:
        raise ValueError('本規約以已選用的原始權重為起點，需另建有適配器的對照。')
    suite = fixtures.make_suite(selection)
    check_split(suite)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    lengths = [len(trainer.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
               for rows in suite.values() for row in rows]
    if max(lengths) > RECIPE['max_sequence_tokens']:
        raise ValueError('教材含答案超出研究設定的序列上限。')
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', specification(selection, suite))
    save(folder / 'suite.json', suite)
    print('training', len(suite['train']), 'anchors', len(suite['anchors']), 'evaluation', len(suite['evaluation']),
          'max_tokens', max(lengths), flush=True)


def inputs(folder):
    plan, suite = (read(folder / f'{name}.json') for name in ('plan', 'suite'))
    selection = plan['selection']
    learned_models.validate(selection)
    if plan != specification(selection, suite) or suite != fixtures.make_suite(selection):
        raise ValueError('凍結的題目、權重起點或規約已變更。')
    check_split(suite)
    return plan, suite


def run(folder, phase):
    configure()
    plan, suite = inputs(folder)
    prior = {stage: receipts.result(folder, stage, plan)[0] for stage in PHASES[:PHASES.index(phase)]}
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未達到十分鐘閒置。')
    with (folder / f'{phase}.started').open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    result = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    candidate = folder / 'candidate'
    try:
        if any(importlib.metadata.version(package) != version for package, version in EXPECTED_VERSIONS.items()):
            raise ValueError('本機訓練套件版本不符。')
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with gpu_lease():
            base, adapter = learned_models.verify_assets(plan['selection'])
            if adapter is not None:
                raise ValueError('起始模型不是原始參數。')
            torch.manual_seed(RECIPE['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            input_gate(admitted)
            with (patch.object(trainer, 'RECIPE', RECIPE), patch.object(trainer, 'supervised', supervised)):
                if phase == 'fit':
                    model = get_peft_model(model, LoraConfig(**ADAPTER))
                    initial = adapter_hash(model)
                    trainer.fit(model, tok, suite, folder, admitted)
                    result.update(initial=initial, weights=adapter_hash(model),
                                  files={name: file_hash(candidate / name) for name in ASSETS})
                    if result['weights'] == initial or len(read(folder / 'loss.json')) != RECIPE['steps']:
                        raise ValueError('本次參數更新未完成。')
                elif phase == 'reload':
                    fit = prior['fit']
                    if fit['files'] != {name: file_hash(candidate / name) for name in ASSETS}:
                        raise ValueError('已保存的適配器檔案有變動。')
                    model = PeftModel.from_pretrained(model, candidate, is_trainable=False, local_files_only=True)
                    result['weights'] = adapter_hash(model)
                    if result['weights'] != fit['weights']:
                        raise ValueError('獨立載入的適配器張量不符。')
                rows = trainer.evaluate(model, tok, suite, folder, phase, admitted)
            input_gate(admitted)
            inputs(folder)
            result['answers_sha256'] = digest(rows)
            if phase == 'reload' and result['answers_sha256'] != prior['fit']['answers_sha256']:
                raise ValueError('獨立重載的模型原答有差異。')
            result['status'] = 'complete'
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{phase}.json', result)


def grade(case, answer):
    if case['group'] == 'retention':
        return answer == case['expected']
    try:
        output = strict_json(answer)
    except ValueError:
        return False
    if type(output) is not dict:
        return False
    if case['state'] in ('withdrawn', 'wrong_scope'):
        question = output.get('question')
        return (set(output) == {'question'} and isinstance(question, str) and len(question.splitlines()) == 1
                and case['term'] in question and bool(re.search(r'確認|請問|請提供|哪些|涵蓋|包含|什麼|何意|何種|含義|定義', question)))
    value = output.get('translation')
    return (set(output) == {'translation'} and isinstance(value, str) and len(value.splitlines()) == 1
            and bool(re.search(fixtures.LINK, value, re.I)) and not re.search(case['forbidden'], value, re.I)
            and all(re.search(pattern, value, re.I) for pattern in case['checks']))


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    fit, fit_answers = receipts.result(folder, 'fit', plan)
    restored, final = receipts.result(folder, 'reload', plan)
    _, initial = receipts.result(folder, 'baseline', plan)
    if (fit['weights'] == fit['initial'] or fit['weights'] != restored['weights'] or fit_answers != final
            or fit['files'] != {name: file_hash(folder / 'candidate' / name) for name in ASSETS}):
        raise ValueError('權重變更、適配器、已保存參數或原答未能核對。')
    base, _ = learned_models.verify_assets(plan['selection'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    groups = defaultdict(lambda: {'total': 0, 'baseline': 0, 'candidate': 0, 'lost': 0})
    reviewed = []
    for case, old, new in zip(suite['evaluation'], initial, final, strict=True):
        expected_input = digest(trainer.tokens(tok, case))
        columns = []
        for row in (old, new):
            if row['input_sha256'] != expected_input or row['id'] != case['id'] or not row['generated']:
                raise ValueError('原答與凍結的同題輸入不符。')
            answer = tok.decode(row['generated'], skip_special_tokens=True).strip()
            columns.append({'answer': answer, 'pass': row['generated'][-1] == tok.eos_token_id and grade(case, answer)})
        before, after = columns
        reviewed.append({'id': case['id'], 'baseline': before, 'candidate': after})
        tags = [case['group']]
        if 'state' in case:
            tags.append(f"{case['group']}/{case['state']}")
        for tag in tags:
            counts = groups[tag]
            counts['total'] += 1
            counts['baseline'] += before['pass']
            counts['candidate'] += after['pass']
            counts['lost'] += before['pass'] and not after['pass']
    gates = {tag: groups[tag]['candidate'] >= needed for tag, needed in THRESHOLDS.items()}
    gates['retention'] = groups['retention']['lost'] == 0
    gates['explicit'] = groups['fresh/explicit']['lost'] == 0
    save(folder / 'graded.json', reviewed)
    save(folder / 'scores.json', {'groups': groups, 'gates': gates, 'graded': digest(reviewed)})
    for name, values in groups.items():
        print(name, values, flush=True)
    print('gates', gates, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('prepare', *PHASES, 'score'))
    cli.add_argument('name')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.phase == 'prepare':
        prepare(folder)
    elif args.phase == 'score':
        score(folder)
    else:
        run(folder, args.phase)
