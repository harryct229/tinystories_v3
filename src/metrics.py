import math

import textstat
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu


def _ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: list[str], n: int) -> float:
    total, unique = 0, set()
    for t in texts:
        grams = _ngrams(t.split(), n)
        total += len(grams)
        unique.update(grams)
    return len(unique) / total if total else 0.0


def self_bleu(texts: list[str]) -> float:
    if len(texts) < 2:
        return 0.0
    smooth = SmoothingFunction().method1
    scores = []
    tokenised = [t.split() for t in texts]
    for i, hyp in enumerate(tokenised):
        refs = [tokenised[j] for j in range(len(tokenised)) if j != i]
        scores.append(sentence_bleu(refs, hyp, smoothing_function=smooth))
    return sum(scores) / len(scores)


def flesch(texts: list[str]) -> float:
    vals = [textstat.flesch_reading_ease(t) for t in texts if t.strip()]
    return sum(vals) / len(vals) if vals else 0.0


def perplexity_from_stats(total_loss: float, total_tokens: int) -> float:
    return math.exp(total_loss / total_tokens)
