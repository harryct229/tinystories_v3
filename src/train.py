import argparse
import os

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from peft import get_peft_model

from src.arms import BASE_MODEL, get_arm, to_lora_config
from src.data import build_example, load_train_subset
from src.heartbeat import HeartbeatCallback

os.environ.setdefault("WANDB_PROJECT", "tinystories_v3")


def build_trainer(
    arm_key, tokenizer, model, train_rows, out_dir,
    epochs=2, batch_size=16, grad_accum=2, report_to="wandb",
):
    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="no",
        report_to=report_to,
        run_name=get_arm(arm_key).name,
    )
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)
    return Trainer(
        model=model,
        args=args,
        train_dataset=train_rows,
        data_collator=collator,
        callbacks=[HeartbeatCallback(every=50)],
    )


def train(arm_key: str, subset_size=50000, epochs=2, out_root="artifacts", push=False) -> str:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
    model = get_peft_model(model, to_lora_config(get_arm(arm_key)))
    model.print_trainable_parameters()

    raw = load_train_subset(subset_size)
    train_rows = raw.map(
        lambda r: build_example(r, tokenizer), remove_columns=raw.column_names
    )

    arm = get_arm(arm_key)
    out_dir = f"{out_root}/{arm.name}"
    trainer = build_trainer(arm_key, tokenizer, model, train_rows, out_dir, epochs)
    trainer.train()
    trainer.save_model(out_dir)

    if push:
        model.push_to_hub(f"congthanh991/tsv3-smollm135-{arm.name}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B", "C"])
    ap.add_argument("--subset-size", type=int, default=50000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    train(a.arm, a.subset_size, a.epochs, push=a.push)
