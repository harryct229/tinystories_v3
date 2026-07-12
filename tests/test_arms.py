import re

from transformers import LlamaConfig, LlamaForCausalLM
from peft import get_peft_model

from src.arms import get_arm, to_lora_config, ATTN_QV, ALL_LINEAR


def test_arm_a_targets_qv_all_layers():
    arm = get_arm("A")
    assert arm.target_modules == ATTN_QV
    assert arm.layers_to_transform is None


def test_arm_b_targets_last_third_layers():
    arm = get_arm("B")
    assert arm.target_modules == ATTN_QV
    assert arm.layers_to_transform == list(range(20, 30))


def test_arm_c_targets_all_linear():
    arm = get_arm("C")
    assert arm.target_modules == ALL_LINEAR
    assert arm.layers_to_transform is None


def test_to_lora_config_carries_rank_and_targets():
    cfg = to_lora_config(get_arm("C"))
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert set(cfg.target_modules) == set(ALL_LINEAR)


def _lora_layer_indices(arm_key):
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=30, num_attention_heads=4, num_key_value_heads=2,
    )
    model = get_peft_model(LlamaForCausalLM(cfg), to_lora_config(get_arm(arm_key)))
    idxs = set()
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and len(mod.lora_A) > 0:
            m = re.search(r"layers\.(\d+)\.", name)
            if m:
                idxs.add(int(m.group(1)))
    return idxs


def test_arm_b_lora_confined_to_last_third():
    assert _lora_layer_indices("B") == set(range(20, 30))


def test_arm_a_lora_covers_all_layers():
    assert _lora_layer_indices("A") == set(range(30))
