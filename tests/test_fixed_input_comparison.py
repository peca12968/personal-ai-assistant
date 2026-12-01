import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.learning import compare_fixed_inputs as comparison


class FixedInputTests(unittest.TestCase):
    def test_duplicate_case_and_changed_roles_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / 'suite.json'
            case = {'id': 'q', 'expected': None, 'messages': [
                {'role': 'system', 'content': 'general'}, {'role': 'user', 'content': 'question'}]}
            suite.write_text(json.dumps([case, case]), encoding='utf8')
            with self.assertRaises(ValueError):
                comparison.read_cases(suite)
            case['messages'].reverse()
            suite.write_text(json.dumps([case]), encoding='utf8')
            with self.assertRaises(ValueError):
                comparison.read_cases(suite)

    def test_verifier_retokenizes_and_regrades_every_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cases = [{'id': 'q', 'messages': [{'role': 'system', 'content': 'g'},
                                              {'role': 'user', 'content': 'q'}], 'expected': 'result'}]
            (folder / 'suite.json').write_text(json.dumps(cases), encoding='utf8')
            models = {'base': {}, 'parent': {'p': 1}, 'candidate': {'data_dir': tmp, 'batch': {'id': '2'}}}
            rows = [{'selection': name, 'id': 'q', 'input_tokens': 2, 'input_sha256': comparison.digest([4, 2]),
                     'output_tokens': 2, 'status': 'answered', 'answer': 'result', 'exact': True, 'thinking': False}
                    for name in models]
            report = {'status': 'complete', 'suite_sha256': comparison.digest(cases),
                      'selections': models, 'rows': rows}
            def save():
                (folder / 'report.json').write_text(json.dumps(report), encoding='utf8')
            tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [4, 2])
            library = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer))
            with (patch.dict('sys.modules', transformers=library),
                  patch.object(comparison.learned_models, 'validate'),
                  patch.object(comparison.learned_models, 'verify_assets', return_value=(folder, None)),
                  patch.object(comparison.learned_models, 'select', side_effect=lambda *a, **kw:
                               models['parent' if 'batch' in kw else 'base']),
                  patch.object(comparison.learning_batches, 'folder', return_value=folder),
                  patch.object(comparison.learning_batches, 'read_manifest', return_value={'parent': {'id': '1'}})):
                save()
                self.assertEqual(comparison.verify(folder)['answered'], 3)
                for key, value in [('exact', False), ('answer', 'other'), ('input_sha256', 'different'),
                                   ('input_tokens', 1), ('status', 'empty_answer'), ('selection', 'base')]:
                    with self.subTest(key=key), patch.dict(rows[-1], {key: value}):
                        save()
                        with self.assertRaises(ValueError):
                            comparison.verify(folder)
                rows.pop()
                save()
                with self.assertRaises(ValueError):
                    comparison.verify(folder)


    @unittest.skipUnless(importlib.util.find_spec('peft'), 'requires the optional local ML runtime')
    def test_parent_blend_preserves_fp32_parameters_on_bf16_base(self):
        import torch
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)

            def forward(self, x):
                return self.proj(x)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = LoraConfig(r=2, lora_alpha=4, target_modules=['proj'])
            parent = get_peft_model(Tiny(), config)
            current = get_peft_model(Tiny(), config)
            with torch.no_grad():
                for i, model in enumerate((parent, current)):
                    layer = model.base_model.model.proj
                    layer.lora_A['default'].weight.fill_(0.12345 + i)
                    layer.lora_B['default'].weight.fill_(0.34567 + i)
            parent.save_pretrained(str(folder))
            state = get_peft_model_state_dict(current)
            original = {k: v.clone() for k, v in state.items()}
            with patch.object(comparison.learned_models, 'verify_assets', return_value=(folder, folder)):
                self.assertEqual(comparison.load_parent_blend(current, {}), 1)
            layer = current.base_model.model.proj
            self.assertEqual(list(layer.active_adapters), ['default', 'earlier'])
            self.assertEqual(layer.scaling, {'default': 1.0, 'earlier': 1.0})
            for key, value in get_peft_model_state_dict(current, adapter_name='earlier').items():
                self.assertTrue(value.equal(get_peft_model_state_dict(parent)[key]))
            for key, value in get_peft_model_state_dict(current).items():
                self.assertTrue(value.equal(original[key]))
