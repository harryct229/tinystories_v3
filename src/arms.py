from dataclasses import dataclass

from peft import LoraConfig

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M"
NUM_LAYERS = 30
ATTN_QV = ["q_proj", "v_proj"]
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class Arm:
    name: str
    target_modules: list
    layers_to_transform: list | None  # None = all layers
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05


ARMS = {
    "A": Arm("A-qv-all", ATTN_QV, None),
    "B": Arm("B-qv-last3", ATTN_QV, list(range(20, 30))),
    "C": Arm("C-alllinear", ALL_LINEAR, None),
}


def get_arm(key: str) -> Arm:
    if key not in ARMS:
        raise KeyError(f"unknown arm {key!r}; choose from {sorted(ARMS)}")
    return ARMS[key]


def to_lora_config(arm: Arm) -> LoraConfig:
    kwargs = dict(
        r=arm.r,
        lora_alpha=arm.lora_alpha,
        lora_dropout=arm.lora_dropout,
        target_modules=arm.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if arm.layers_to_transform is not None:
        kwargs["layers_to_transform"] = arm.layers_to_transform
        kwargs["layers_pattern"] = "layers"
    return LoraConfig(**kwargs)
