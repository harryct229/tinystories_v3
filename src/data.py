from datasets import load_dataset

DATASET_ID = "klusai/ds-tf1-en-3m"


def format_context(row: dict) -> str:
    return f"{row['system_message'].strip()}\n\n{row['prompt'].strip()}\n\n"


def build_example(row: dict, tokenizer, max_len: int = 512) -> dict:
    context = format_context(row)
    ctx_ids = tokenizer(context)["input_ids"]  # includes BOS
    tgt_ids = tokenizer(
        row["fable"].strip(), add_special_tokens=False
    )["input_ids"] + [tokenizer.eos_token_id]

    input_ids = (ctx_ids + tgt_ids)[:max_len]
    labels = ([-100] * len(ctx_ids) + tgt_ids)[:max_len]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _take(split: str, n: int, seed: int):
    ds = load_dataset(DATASET_ID, split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    rows = list(ds.take(n))
    from datasets import Dataset

    return Dataset.from_list(rows)


def load_train_subset(n: int = 50000, seed: int = 42):
    return _take("train", n, seed)


def load_eval_subset(n: int = 500, seed: int = 42):
    return _take("validation", n, seed)
