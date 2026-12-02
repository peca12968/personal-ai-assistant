"""Build the pinned 27B training sequence without loading any weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assistant.local_worker import SYSTEM_GUIDANCE
from scripts.learning.protocol import digest


MAX_SEQUENCE = 384
TOKENIZER_FILES = {
    'tokenizer.json': (12809320, '0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3'),
    'tokenizer_config.json': (9984, '207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e'),
    'chat_template.jinja': (9004, 'af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375'),
}


def pinned_bytes(source, name):
    size, digest = TOKENIZER_FILES[name]
    with (source / name).open('rb') as stream:
        contents = stream.read(size + 1)
    if len(contents) != size or hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError('27B 訓練分詞器或角色範本與指定版本不符。')
    return contents


class TrainingInputError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class TrainingTokenizer:
    def __init__(self, source):
        from tokenizers import Tokenizer

        pinned_bytes(source, 'tokenizer_config.json')
        pinned_bytes(source, 'chat_template.jinja')
        self.backend = Tokenizer.from_buffer(pinned_bytes(source, 'tokenizer.json'))
        self.reserved = {ident for ident, token in self.backend.get_added_tokens_decoder().items() if token.special}
        self.end = self.backend.token_to_id('<|im_end|>')

    def ids(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def example(self, row):
        prompt = row['prompt'].strip()
        answer = self.ids(row['answer'])
        if not answer or not self.reserved.isdisjoint(self.ids(row['prompt']) + answer):
            raise TrainingInputError('reserved', '訓練內容含保留的角色或控制標記，或沒有有效答案。')
        if prompt.startswith('<tool_response>') and prompt.endswith('</tool_response>'):
            raise TrainingInputError('tool_response', '請把工具結果改寫成清楚的使用者問題。')
        prefix = self.ids(f'<|im_start|>system\n{SYSTEM_GUIDANCE.strip()}<|im_end|>\n'
                          f'<|im_start|>user\n{prompt}<|im_end|>\n'
                          '<|im_start|>assistant\n<think>\n\n</think>\n\n')
        target = answer + [self.end]
        return prefix + target, target


def training_input_evidence(sequence, target):
    if not 0 < len(target) < len(sequence) or sequence[-len(target):] != target:
        raise ValueError('訓練答案與實際序列的尾段不符。')
    return {'sequence_tokens': len(sequence), 'target_tokens': len(target),
            'sequence_sha256': digest(sequence), 'target_sha256': digest(target)}


if __name__ == '__main__':
    from assistant.qwen27_engine import ASSETS

    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', action='store_true', help='show counts and hashes of the input and supervised target')
    options = parser.parse_args()
    rows = json.loads(sys.stdin.buffer.read(256 * 1024 + 1))
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8 or any(
        not isinstance(row, dict) or set(row) != {'prompt', 'answer'} or any(
            not isinstance(value, str) or not 1 <= len(value) <= 2000 for value in row.values()) for row in rows
    ):
        raise ValueError('訓練分詞只接受本批已確認的問答。')
    tokenizer = TrainingTokenizer(ASSETS / 'train')
    results = []
    for row in rows:
        try:
            sequence, target = tokenizer.example(row)
            results.append(training_input_evidence(sequence, target) if options.evidence else len(sequence))
        except TrainingInputError as error:
            results.append(error.code)
    sys.stdout.write(json.dumps(results))
