"""Score complete allowed answer strings including EOS using the loaded local model."""
import math

from scripts.learning.protocol import digest
from scripts.learning.synthetic_preference_preservation import prompt


def winner(log_probabilities):
    if len(log_probabilities) < 2 or not all(math.isfinite(p) and p <= 0 for p in log_probabilities.values()):
        raise ValueError('需要至少兩個有限的完整選項機率。')
    best = max(log_probabilities.values())
    matches = [label for label, score in log_probabilities.items() if score == best]
    return matches[0] if len(matches) == 1 else None


def rank(model, tokenizer, question, labels):
    import torch

    prefix = prompt(tokenizer, question)
    scores, token_ids = {}, {}
    if not prefix or len(set(labels)) != len(labels):
        raise ValueError('選項或輸入不完整。')
    with torch.inference_mode():
        for label in labels:
            ids = tokenizer.encode(label, add_special_tokens=False)
            if not ids or not set(ids).isdisjoint(tokenizer.all_special_ids):
                raise ValueError('選項含有不適用的特殊 token。')
            ids.append(tokenizer.eos_token_id)
            if len(prefix) + len(ids) > 24576:
                raise ValueError('選項和完整輸入超過研究長度上限。')
            tokens = torch.tensor([prefix + ids[:-1]], device=model.device)
            logits = model(input_ids=tokens, use_cache=False, logits_to_keep=len(ids)).logits[0].float()
            log_probs = logits.log_softmax(-1)
            selected = log_probs.gather(1, torch.tensor(ids, device=model.device)[:, None])
            scores[label] = selected.double().sum().item()
            token_ids[label] = ids
    return {'answer': winner(scores), 'log_probabilities': scores, 'option_tokens': token_ids,
            'input_sha256': digest(prefix)}
