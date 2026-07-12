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
