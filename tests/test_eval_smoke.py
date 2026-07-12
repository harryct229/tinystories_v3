from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from src.arms import BASE_MODEL
from src.eval import compute_perplexity, generate_fables, reffree_metrics


def _tiny():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg), tok


ROWS = [
    {"system_message": "sys", "prompt": "p", "fable": "a small fable"},
    {"system_message": "sys", "prompt": "q", "fable": "another tiny tale"},
]


def test_compute_perplexity_positive():
    model, tok = _tiny()
    ppl = compute_perplexity(model, tok, ROWS, max_len=32, device="cpu")
    assert ppl > 0


def test_generate_fables_returns_texts():
    model, tok = _tiny()
    outs = generate_fables(model, tok, ROWS, n=2, max_new_tokens=4, device="cpu")
    assert len(outs) == 2 and all(isinstance(t, str) for t in outs)


def test_reffree_metrics_keys():
    m = reffree_metrics(["the cat sat", "a dog ran fast today"])
    assert set(m) == {"distinct_1", "distinct_2", "self_bleu", "flesch"}
