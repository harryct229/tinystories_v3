import os

from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from peft import get_peft_model

from src.arms import BASE_MODEL, get_arm, to_lora_config
from src.export_gguf import write_modelfile, merge_adapter


def test_write_modelfile_has_template_and_stop(tmp_path):
    out = tmp_path / "Modelfile"
    text = write_modelfile("m.Q8_0.gguf", "You are a fable writer.", str(out))
    assert "FROM ./m.Q8_0.gguf" in text
    assert "{{ .System }}" in text and "{{ .Prompt }}" in text
    assert 'PARAMETER stop "<|endoftext|>"' in text
    assert "You are a fable writer." in text
    assert os.path.exists(out)


def test_merge_adapter_writes_model(tmp_path):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    base = LlamaForCausalLM(cfg)
    # Save a CLEAN base to disk BEFORE get_peft_model (which injects LoRA in place).
    base.save_pretrained(str(tmp_path / "base"))
    tok.save_pretrained(str(tmp_path / "base"))
    adapter_dir = tmp_path / "adapter"
    peft_model = get_peft_model(base, to_lora_config(get_arm("A")))
    peft_model.save_pretrained(str(adapter_dir))

    out = tmp_path / "merged"
    merge_adapter(str(adapter_dir), str(out), base_model=str(tmp_path / "base"))
    assert os.path.exists(out / "config.json")
