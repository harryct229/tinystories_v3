import os

from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from peft import get_peft_model

from src.arms import BASE_MODEL, get_arm, to_lora_config
from src.data import build_example
from src.train import build_trainer


def _tiny_model_and_tok():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg), tok


def test_smoke_train_saves_adapter(tmp_path):
    model, tok = _tiny_model_and_tok()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = get_peft_model(model, to_lora_config(get_arm("A")))
    rows = [
        {"system_message": "sys", "prompt": "p", "fable": "a small fable ends here"}
        for _ in range(8)
    ]
    train_rows = [build_example(r, tok, max_len=64) for r in rows]

    out = tmp_path / "adapter"
    trainer = build_trainer(
        "A", tok, model, train_rows, str(out),
        epochs=1, batch_size=2, grad_accum=1, report_to="none",
    )
    trainer.train()
    trainer.save_model(str(out))
    assert os.path.exists(out / "adapter_config.json")
