# tinystories_v3 — LoRA Adapter-Placement Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune SmolLM2-135M on TF1-EN-3M with LoRA under three adapter-placement configs, evaluate them, and export the best (plus the base) as GGUF for import into the sibling `tinystory-vn` app.

**Architecture:** Python training repo run on Colab L4. Pure-logic modules (data formatting with prompt-masking, metrics, judge parsing, arm configs) are unit-tested on CPU; the training/eval/export scripts are exercised with tiny CPU smoke runs. Adapters push to HF Hub; metrics stream to W&B. Export merges an adapter into the base and converts to GGUF via llama.cpp.

**Tech Stack:** PyTorch, HuggingFace `transformers` + `peft` + `datasets` + `accelerate`, `bitsandbytes` (judge only), `wandb`, `huggingface_hub`, `nltk`, `textstat`, `pytest`. GGUF via `llama.cpp`. Serving target: Ollama (in tinystory-vn).

## Global Constraints

- **Base model:** `HuggingFaceTB/SmolLM2-135M` (base, non-instruct). LlamaForCausalLM, `num_hidden_layers=30`, `hidden_size=576`, `vocab_size=49152`, `tie_word_embeddings=true`, bf16, `eos_token = "<|endoftext|>"` (id 0).
- **Dataset:** `klusai/ds-tf1-en-3m`, config `default`. Splits: `train` (2.8M), `validation` (100K), `test` (100K). Columns used: `system_message`, `prompt`, `fable`.
- **Task:** conditional. Training input text = `f"{system_message.strip()}\n\n{prompt.strip()}\n\n"`; target = `fable.strip() + eos`. Loss on target tokens only (context tokens labelled `-100`).
- **Data scale:** fixed **50,000**-row train subset, `seed=42`; **2** epochs; eval on a fixed **500**-row subset of `validation`, `seed=42`.
- **Max sequence length:** `512`.
- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`. Rank fixed across all arms.
- **Arms** (all on SmolLM2-135M, 30 layers):
  - `A-qv-all`: `target_modules=["q_proj","v_proj"]`, all layers.
  - `B-qv-last3`: `target_modules=["q_proj","v_proj"]`, `layers_to_transform=[20..29]` (last third), `layers_pattern="layers"`.
  - `C-alllinear`: `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`, all layers.
  - `base`: no adapter (reference floor; eval only, never trained).
- **Optimizer:** AdamW, `lr=2e-4`, `lr_scheduler_type="cosine"`, `warmup_ratio=0.03`, `bf16=True`, `per_device_train_batch_size=16`, `gradient_accumulation_steps=2`, `logging_steps=10`.
- **Eval metrics:** validation **perplexity** (primary, teacher-forced, loss on fable tokens only) + reference-free `Distinct-1`, `Distinct-2`, `Self-BLEU`, `Flesch Reading Ease` on generated fables + single local judge (`Qwen/Qwen2.5-7B-Instruct`, 4-bit) scoring 4 axes (`grammar`, `creativity`, `moral_clarity`, `prompt_adherence`) on ~50 generations/arm.
- **Generation for eval:** greedy-off — `do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.3, max_new_tokens=400`. Generate 100 fables/arm; ref-free metrics use all 100; judge scores the first 50.
- **W&B:** project `tinystories_v3`; run name = arm name + short git sha (e.g. `A-qv-all@c2b905d`).
- **HF Hub adapter repos:** `congthanh991/tsv3-smollm135-<arm>` (e.g. `congthanh991/tsv3-smollm135-A-qv-all`).
- **Env:** `HF_TOKEN`, `WANDB_API_KEY` read from `.env` locally (gitignored) or Colab secrets. Never commit `.env`.
- **Export:** GGUF quantization `Q8_0`. Register two models in tinystory-vn `config/models.json`: `tsv3-smollm135-base` (`kind: base`), `tsv3-smollm135-best` (`kind: finetuned`).
- **Style:** DRY, YAGNI, TDD, frequent commits. Python 3.11.

---

## File Structure

```
tinystories_v3/
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── env.py            # load HF_TOKEN / WANDB_API_KEY
│   ├── arms.py           # arm definitions -> peft LoraConfig
│   ├── data.py           # prompt formatting, prompt-masking, subset loaders
│   ├── metrics.py        # distinct_n, self_bleu, flesch, perplexity_from_stats
│   ├── judge.py          # build_judge_prompt + robust parse_scores
│   ├── heartbeat.py      # TrainerCallback: timestamped heartbeat + W&B ping
│   ├── train.py          # LoRA training per arm
│   ├── eval.py           # perplexity + ref-free metrics + generation
│   ├── run_judge.py      # load Qwen2.5-7B 4-bit, score generations
│   └── export_gguf.py    # merge adapter + write Ollama Modelfile
├── tests/
│   ├── test_env.py
│   ├── test_arms.py
│   ├── test_data.py
│   ├── test_metrics.py
│   ├── test_judge.py
│   ├── test_heartbeat.py
│   ├── test_train_smoke.py
│   ├── test_eval_smoke.py
│   └── test_export.py
├── notebooks/
│   └── colab_runner.ipynb
├── README.md
├── REPORT.md
├── CONTEXT.md            # (exists)
└── docs/adr/0001..0004   # (exist)
```

---

### Task 1: Scaffolding — dependencies, env loader, arm configs

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py` (empty)
- Create: `src/env.py`
- Create: `src/arms.py`
- Test: `tests/test_env.py`, `tests/test_arms.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `src/env.py`: `load_env(path: str = ".env") -> dict` → `{"HF_TOKEN": str|None, "WANDB_API_KEY": str|None}` (also sets `os.environ`).
  - `src/arms.py`: constants `BASE_MODEL: str`, `NUM_LAYERS: int = 30`, `ATTN_QV: list[str]`, `ALL_LINEAR: list[str]`; dataclass `Arm(name, target_modules, layers_to_transform, r=16, lora_alpha=32, lora_dropout=0.05)`; `ARMS: dict[str, Arm]` keyed `"A"|"B"|"C"`; `get_arm(key: str) -> Arm`; `to_lora_config(arm: Arm) -> peft.LoraConfig`.

- [ ] **Step 1: Write `requirements.txt`**

```
torch
transformers>=4.44
peft>=0.12
accelerate>=0.33
datasets>=2.20
bitsandbytes>=0.43
huggingface_hub>=0.24
wandb>=0.17
nltk>=3.8
textstat>=0.7
python-dotenv>=1.0
pytest>=8.0
```

- [ ] **Step 2: Write the failing tests**

`tests/test_env.py`:
```python
from src.env import load_env


def test_load_env_reads_keys(tmp_path):
    env = tmp_path / ".env"
    env.write_text("HF_TOKEN=hf_abc\nWANDB_API_KEY=wb_xyz\n")
    out = load_env(str(env))
    assert out["HF_TOKEN"] == "hf_abc"
    assert out["WANDB_API_KEY"] == "wb_xyz"
```

`tests/test_arms.py`:
```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_env.py tests/test_arms.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.env'` / `'src.arms'`.

- [ ] **Step 4: Implement `src/env.py`**

```python
import os

from dotenv import load_dotenv


def load_env(path: str = ".env") -> dict:
    """Load HF_TOKEN and WANDB_API_KEY from a .env file into os.environ."""
    load_dotenv(path, override=False)
    return {
        "HF_TOKEN": os.environ.get("HF_TOKEN"),
        "WANDB_API_KEY": os.environ.get("WANDB_API_KEY"),
    }
```

- [ ] **Step 5: Implement `src/arms.py`**

```python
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
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_env.py tests/test_arms.py -v`
Expected: PASS (4 arms tests + 1 env test).

- [ ] **Step 7: Commit**

```bash
git add requirements.txt src/__init__.py src/env.py src/arms.py tests/test_env.py tests/test_arms.py
git commit -m "feat: scaffolding, env loader, and LoRA arm configs"
```

---

### Task 2: Data pipeline — prompt formatting, prompt-masking, subset loaders

**Files:**
- Create: `src/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `src.arms.BASE_MODEL` (for the default tokenizer in tests).
- Produces:
  - `format_context(row: dict) -> str` → `f"{row['system_message'].strip()}\n\n{row['prompt'].strip()}\n\n"`.
  - `build_example(row: dict, tokenizer, max_len: int = 512) -> dict` → `{"input_ids": list[int], "attention_mask": list[int], "labels": list[int]}` with context tokens masked to `-100` and `eos` appended after the fable.
  - `load_train_subset(n: int = 50000, seed: int = 42) -> datasets.Dataset` (streamed then materialised).
  - `load_eval_subset(n: int = 500, seed: int = 42) -> datasets.Dataset`.

- [ ] **Step 1: Write the failing tests**

`tests/test_data.py`:
```python
from transformers import AutoTokenizer

from src.arms import BASE_MODEL
from src.data import format_context, build_example

TOK = AutoTokenizer.from_pretrained(BASE_MODEL)

ROW = {
    "system_message": "You are a fable writer.",
    "prompt": "Create a fable.\n- Main Character: a clever skunk",
    "fable": "Once upon a time a skunk learned to share.",
}


def test_format_context_joins_system_and_prompt():
    ctx = format_context(ROW)
    assert ctx == "You are a fable writer.\n\nCreate a fable.\n- Main Character: a clever skunk\n\n"


def test_build_example_masks_context_tokens():
    ex = build_example(ROW, TOK, max_len=512)
    ctx_len = len(TOK(format_context(ROW))["input_ids"])
    # every context-position label is masked
    assert ex["labels"][:ctx_len] == [-100] * ctx_len
    # at least one target position is not masked
    assert any(l != -100 for l in ex["labels"][ctx_len:])
    # input_ids, labels, attention_mask same length
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])


def test_build_example_ends_with_eos_on_target():
    ex = build_example(ROW, TOK, max_len=512)
    assert ex["input_ids"][-1] == TOK.eos_token_id
    assert ex["labels"][-1] == TOK.eos_token_id


def test_build_example_respects_max_len():
    ex = build_example(ROW, TOK, max_len=8)
    assert len(ex["input_ids"]) == 8
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data'`.

- [ ] **Step 3: Implement `src/data.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data.py -v`
Expected: PASS (4 tests). (Downloads the SmolLM2 tokenizer once; no dataset download — loaders are not exercised in unit tests.)

- [ ] **Step 5: Commit**

```bash
git add src/data.py tests/test_data.py
git commit -m "feat: data pipeline with completion-only prompt masking"
```

---

### Task 3: Reference-free metrics + perplexity helper

**Files:**
- Create: `src/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: nothing (pure functions).
- Produces:
  - `distinct_n(texts: list[str], n: int) -> float` — unique n-grams / total n-grams over the corpus.
  - `self_bleu(texts: list[str]) -> float` — mean BLEU of each text against all others (nltk, smoothing method1).
  - `flesch(texts: list[str]) -> float` — mean Flesch Reading Ease across texts.
  - `perplexity_from_stats(total_loss: float, total_tokens: int) -> float` — `exp(total_loss / total_tokens)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_metrics.py`:
```python
import math

from src.metrics import distinct_n, self_bleu, flesch, perplexity_from_stats


def test_distinct_1_all_unique():
    assert distinct_n(["a b c"], 1) == 1.0


def test_distinct_1_with_repeats():
    # tokens: a a b -> unique {a,b}=2, total=3
    assert distinct_n(["a a b"], 1) == 2 / 3


def test_self_bleu_identical_texts_is_high():
    score = self_bleu(["the cat sat", "the cat sat", "the cat sat"])
    assert score > 0.5


def test_self_bleu_disjoint_texts_is_low():
    score = self_bleu(["alpha beta gamma", "one two three", "red green blue"])
    assert score < 0.2


def test_flesch_returns_number():
    val = flesch(["The cat sat on the mat.", "A dog ran fast."])
    assert isinstance(val, float)


def test_perplexity_from_stats():
    assert perplexity_from_stats(4.0, 2) == math.exp(2.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.metrics'`.

- [ ] **Step 3: Implement `src/metrics.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_metrics.py -v`
Expected: PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add src/metrics.py tests/test_metrics.py
git commit -m "feat: reference-free metrics and perplexity helper"
```

---

### Task 4: Judge prompt + robust score parsing

**Files:**
- Create: `src/judge.py`
- Test: `tests/test_judge.py`

**Interfaces:**
- Consumes: nothing (parsing is pure; generation injected as a callable).
- Produces:
  - `AXES = ["grammar", "creativity", "moral_clarity", "prompt_adherence"]`.
  - `build_judge_prompt(story: str, prompt: str) -> str`.
  - `parse_scores(raw: str) -> dict` → flat int per axis + `"overall": float` + `"rationale": dict`. Robust to nested `{"grammar": {"score": 9, "reason": "..."}}`, flat `{"grammar": 9}`, and malformed JSON.
  - `evaluate(story: str, prompt: str, generate_fn) -> dict` where `generate_fn(prompt: str) -> str`.

- [ ] **Step 1: Write the failing tests**

`tests/test_judge.py`:
```python
from src.judge import AXES, build_judge_prompt, parse_scores, evaluate


def test_build_judge_prompt_contains_story_and_request():
    p = build_judge_prompt("a story", "a request")
    assert "a story" in p and "a request" in p


def test_parse_scores_nested_shape():
    raw = (
        '{"grammar": {"score": 9, "reason": "clean"}, '
        '"creativity": {"score": 7, "reason": "ok"}, '
        '"moral_clarity": {"score": 8, "reason": "clear"}, '
        '"prompt_adherence": {"score": 10, "reason": "all slots"}}'
    )
    out = parse_scores(raw)
    assert out["grammar"] == 9 and out["prompt_adherence"] == 10
    assert out["overall"] == round((9 + 7 + 8 + 10) / 4, 2)
    assert out["rationale"]["grammar"] == "clean"


def test_parse_scores_flat_shape():
    raw = '{"grammar": 6, "creativity": 6, "moral_clarity": 6, "prompt_adherence": 6}'
    out = parse_scores(raw)
    assert all(out[a] == 6 for a in AXES)
    assert out["overall"] == 6.0


def test_parse_scores_missing_axis_defaults_zero():
    raw = '{"grammar": {"score": 5, "reason": "x"}}'
    out = parse_scores(raw)
    assert out["grammar"] == 5
    assert out["creativity"] == 0


def test_evaluate_uses_injected_generate():
    fake = '{"grammar": 8, "creativity": 8, "moral_clarity": 8, "prompt_adherence": 8}'
    out = evaluate("story", "req", generate_fn=lambda p: fake)
    assert out["overall"] == 8.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_judge.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.judge'`.

- [ ] **Step 3: Implement `src/judge.py`** (parser ported from tinystory-vn `app/judge.py`, generation abstracted to a callable)

```python
import json
import re

AXES = ["grammar", "creativity", "moral_clarity", "prompt_adherence"]


def build_judge_prompt(story: str, prompt: str) -> str:
    return (
        "You are a strict judge of children's fables. Given the REQUEST and the STORY, "
        "rate the STORY from 1 to 10 on four axes: grammar, creativity, moral clarity, "
        "prompt adherence. For EACH axis return an object with an integer \"score\" (1-10) "
        "and a short \"reason\" (one sentence, citing specific evidence quoted from the STORY). "
        "Respond ONLY with a JSON object using keys "
        '"grammar","creativity","moral_clarity","prompt_adherence".\n\n'
        f"REQUEST:\n{prompt}\n\nSTORY:\n{story}\n\nJSON:"
    )


def _extract_json(raw: str) -> dict:
    start = raw.find("{")
    if start == -1:
        return {}
    depth, in_str, esc = 0, False, False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start : i + 1])
                except json.JSONDecodeError:
                    return {}
    return {}


def _axis_from_json(data: dict, axis: str) -> tuple[int, str]:
    v = data.get(axis)
    if isinstance(v, dict):
        reason = str(v.get("reason", "")).strip()
        raw_score = v.get("score", 0)
    else:
        reason = ""
        raw_score = v if v is not None else 0
    try:
        score = int(raw_score)
    except (TypeError, ValueError):
        score = 0
    return score, reason


def _axis_from_regex(raw: str, axis: str) -> tuple[int, str]:
    score, reason = 0, ""
    m_score = re.search(rf'"{axis}"\s*:\s*\{{[^{{}}]*?"score"\s*:\s*(\d+)', raw, re.S)
    if m_score:
        score = int(m_score.group(1))
    else:
        m_flat = re.search(rf'"{axis}"\s*:\s*(\d+)', raw)
        if m_flat:
            score = int(m_flat.group(1))
    m_reason = re.search(
        rf'"{axis}"\s*:\s*\{{[^{{}}]*?"reason"\s*:\s*"((?:\\.|[^"\\])*)"', raw, re.S
    )
    if m_reason:
        reason = m_reason.group(1).strip()
    return score, reason


def parse_scores(raw: str) -> dict:
    data = _extract_json(raw)
    out, rationale = {}, {}
    for a in AXES:
        score, reason = _axis_from_json(data, a)
        if score == 0 or not reason:
            r_score, r_reason = _axis_from_regex(raw, a)
            if score == 0:
                score = r_score
            if not reason:
                reason = r_reason
        out[a] = score
        if reason:
            rationale[a] = reason
    out["overall"] = round(sum(out[a] for a in AXES) / len(AXES), 2)
    out["rationale"] = rationale
    return out


def evaluate(story: str, prompt: str, generate_fn) -> dict:
    raw = generate_fn(build_judge_prompt(story, prompt))
    return parse_scores(raw)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_judge.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/judge.py tests/test_judge.py
git commit -m "feat: LLM judge prompt and robust score parser"
```

---

### Task 5: Heartbeat training callback

**Files:**
- Create: `src/heartbeat.py`
- Test: `tests/test_heartbeat.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `format_heartbeat(step: int, logs: dict, elapsed_s: float) -> str` — one-line `HEARTBEAT` string with step, loss, lr, elapsed.
  - `HeartbeatCallback(every: int = 50)` — a `transformers.TrainerCallback` that prints `format_heartbeat(...)` on `on_log` when `step % every == 0`.

- [ ] **Step 1: Write the failing tests**

`tests/test_heartbeat.py`:
```python
from src.heartbeat import format_heartbeat, HeartbeatCallback


def test_format_heartbeat_has_fields():
    line = format_heartbeat(100, {"loss": 1.234, "learning_rate": 2e-4}, 42.0)
    assert "HEARTBEAT" in line
    assert "step=100" in line
    assert "loss=1.234" in line
    assert "42.0s" in line


def test_callback_is_trainer_callback():
    from transformers import TrainerCallback

    assert isinstance(HeartbeatCallback(every=10), TrainerCallback)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_heartbeat.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.heartbeat'`.

- [ ] **Step 3: Implement `src/heartbeat.py`**

```python
import time

from transformers import TrainerCallback


def format_heartbeat(step: int, logs: dict, elapsed_s: float) -> str:
    loss = logs.get("loss")
    lr = logs.get("learning_rate")
    loss_s = f"{loss:.3f}" if isinstance(loss, (int, float)) else "n/a"
    lr_s = f"{lr:.2e}" if isinstance(lr, (int, float)) else "n/a"
    return f"HEARTBEAT step={step} loss={loss_s} lr={lr_s} elapsed={elapsed_s:.1f}s"


class HeartbeatCallback(TrainerCallback):
    """Prints a timestamped heartbeat every `every` logged steps so a Colab
    session is visibly alive and progress is trackable."""

    def __init__(self, every: int = 50):
        self.every = every
        self._start = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._start = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or self._start is None:
            return
        step = state.global_step
        if step % self.every == 0 or step == state.max_steps:
            print(format_heartbeat(step, logs, time.time() - self._start), flush=True)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_heartbeat.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/heartbeat.py tests/test_heartbeat.py
git commit -m "feat: heartbeat trainer callback"
```

---

### Task 6: Training script + CPU smoke test

**Files:**
- Create: `src/train.py`
- Test: `tests/test_train_smoke.py`

**Interfaces:**
- Consumes: `src.arms.{BASE_MODEL, get_arm, to_lora_config}`, `src.data.build_example`, `src.heartbeat.HeartbeatCallback`.
- Produces:
  - `build_trainer(arm_key, tokenizer, model, train_rows, out_dir, epochs, batch_size, grad_accum, report_to)` → configured `transformers.Trainer`.
  - `train(arm_key: str, subset_size=50000, epochs=2, out_root="artifacts", push=False) -> str` (returns adapter output dir). CLI: `python -m src.train --arm A`.

- [ ] **Step 1: Write the failing smoke test** (uses a tiny random Llama so it runs on CPU in seconds; exercises masking → LoRA → one optimizer step → adapter saved)

`tests/test_train_smoke.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_train_smoke.py -v`
Expected: FAIL with `ImportError: cannot import name 'build_trainer' from 'src.train'`.

- [ ] **Step 3: Implement `src/train.py`**

```python
import argparse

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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_train_smoke.py -v`
Expected: PASS (adapter_config.json written). Runs on CPU in seconds.

- [ ] **Step 5: Commit**

```bash
git add src/train.py tests/test_train_smoke.py
git commit -m "feat: LoRA training script with CPU smoke test"
```

---

### Task 7: Eval script — perplexity, generation, ref-free metrics

**Files:**
- Create: `src/eval.py`
- Test: `tests/test_eval_smoke.py`

**Interfaces:**
- Consumes: `src.data.{build_example, format_context}`, `src.metrics.{distinct_n, self_bleu, flesch, perplexity_from_stats}`.
- Produces:
  - `compute_perplexity(model, tokenizer, rows, max_len=512, device=None) -> float`.
  - `generate_fables(model, tokenizer, rows, n=100, max_new_tokens=400, device=None) -> list[str]`.
  - `reffree_metrics(texts: list[str]) -> dict` → `{"distinct_1","distinct_2","self_bleu","flesch"}`.
  - `run_eval(model, tokenizer, rows, n_gen=100) -> dict` → `{"perplexity", **reffree, "generations": list[str]}`.

- [ ] **Step 1: Write the failing smoke test**

`tests/test_eval_smoke.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval_smoke.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.eval'`.

- [ ] **Step 3: Implement `src/eval.py`**

```python
import torch

from src.data import build_example, format_context
from src.metrics import distinct_n, flesch, perplexity_from_stats, self_bleu


def _device(model, device):
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_perplexity(model, tokenizer, rows, max_len=512, device=None):
    device = _device(model, device)
    model.to(device).eval()
    total_loss, total_tokens = 0.0, 0
    for row in rows:
        ex = build_example(row, tokenizer, max_len)
        input_ids = torch.tensor([ex["input_ids"]], device=device)
        labels = torch.tensor([ex["labels"]], device=device)
        with torch.no_grad():
            out = model(input_ids=input_ids, labels=labels)
        n = int((labels != -100).sum().item())
        total_loss += out.loss.item() * n
        total_tokens += n
    return perplexity_from_stats(total_loss, total_tokens)


def generate_fables(model, tokenizer, rows, n=100, max_new_tokens=400, device=None):
    device = _device(model, device)
    model.to(device).eval()
    texts = []
    for row in rows[:n]:
        ctx = format_context(row)
        enc = tokenizer(ctx, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.3,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = out[0][enc["input_ids"].shape[1] :]
        texts.append(tokenizer.decode(gen, skip_special_tokens=True).strip())
    return texts


def reffree_metrics(texts: list[str]) -> dict:
    return {
        "distinct_1": distinct_n(texts, 1),
        "distinct_2": distinct_n(texts, 2),
        "self_bleu": self_bleu(texts),
        "flesch": flesch(texts),
    }


def run_eval(model, tokenizer, rows, n_gen=100) -> dict:
    ppl = compute_perplexity(model, tokenizer, rows)
    gens = generate_fables(model, tokenizer, rows, n=n_gen)
    return {"perplexity": ppl, **reffree_metrics(gens), "generations": gens}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_eval_smoke.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/eval.py tests/test_eval_smoke.py
git commit -m "feat: eval — perplexity, generation, reference-free metrics"
```

---

### Task 8: Judge runner — local Qwen2.5-7B (4-bit) scoring

**Files:**
- Create: `src/run_judge.py`
- Test: extend `tests/test_judge.py` (stub-based; no model download)

**Interfaces:**
- Consumes: `src.judge.{evaluate, AXES}`.
- Produces:
  - `make_qwen_generate_fn(model_id="Qwen/Qwen2.5-7B-Instruct") -> Callable[[str], str]` (loads 4-bit; only called on GPU).
  - `score_generations(pairs: list[tuple[str, str]], generate_fn) -> dict` where each pair is `(story, request_prompt)`; returns mean per-axis scores + `overall` across the batch.

- [ ] **Step 1: Write the failing test** (append to `tests/test_judge.py`)

```python
def test_score_generations_averages_axes():
    from src.run_judge import score_generations

    fake = '{"grammar": 8, "creativity": 6, "moral_clarity": 10, "prompt_adherence": 4}'
    pairs = [("s1", "r1"), ("s2", "r2")]
    out = score_generations(pairs, generate_fn=lambda p: fake)
    assert out["grammar"] == 8.0
    assert out["overall"] == round((8 + 6 + 10 + 4) / 4, 2)
    assert out["n"] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_judge.py::test_score_generations_averages_axes -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.run_judge'`.

- [ ] **Step 3: Implement `src/run_judge.py`**

```python
import torch

from src.judge import AXES, evaluate


def make_qwen_generate_fn(model_id="Qwen/Qwen2.5-7B-Instruct"):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto"
    )

    def generate_fn(prompt: str) -> str:
        messages = [
            {"role": "system", "content": "You are a strict, fair evaluator. Output JSON only."},
            {"role": "user", "content": prompt},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=300, do_sample=False)
        gen = out[0][enc["input_ids"].shape[1] :]
        return tok.decode(gen, skip_special_tokens=True)

    return generate_fn


def score_generations(pairs, generate_fn) -> dict:
    sums = {a: 0 for a in AXES}
    for story, request in pairs:
        res = evaluate(story, request, generate_fn)
        for a in AXES:
            sums[a] += res[a]
    n = len(pairs)
    out = {a: round(sums[a] / n, 2) for a in AXES}
    out["overall"] = round(sum(out[a] for a in AXES) / len(AXES), 2)
    out["n"] = n
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_judge.py -v`
Expected: PASS (6 tests total in the file).

- [ ] **Step 5: Commit**

```bash
git add src/run_judge.py tests/test_judge.py
git commit -m "feat: local Qwen judge runner and batch scoring"
```

---

### Task 9: Export — merge adapter + Ollama Modelfile (+ GGUF command)

**Files:**
- Create: `src/export_gguf.py`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `src.arms.BASE_MODEL`.
- Produces:
  - `write_modelfile(gguf_filename: str, system_message: str, out_path: str) -> str` — writes an Ollama Modelfile whose `TEMPLATE` reproduces the training format (`{{ .System }}\n\n{{ .Prompt }}\n\n`) and stops on `<|endoftext|>`; returns the text.
  - `merge_adapter(adapter_dir: str, out_dir: str, base_model: str = BASE_MODEL) -> str` — loads base + adapter, `merge_and_unload()`, saves merged model + tokenizer to `out_dir`.

- [ ] **Step 1: Write the failing tests**

`tests/test_export.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_export.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.export_gguf'`.

- [ ] **Step 3: Implement `src/export_gguf.py`**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.arms import BASE_MODEL

MODELFILE_TEMPLATE = '''FROM ./{gguf}
TEMPLATE """{{{{ .System }}}}

{{{{ .Prompt }}}}

"""
SYSTEM """{system}"""
PARAMETER temperature 0.8
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.3
PARAMETER num_ctx 1024
PARAMETER stop "<|endoftext|>"
'''


def write_modelfile(gguf_filename: str, system_message: str, out_path: str) -> str:
    text = MODELFILE_TEMPLATE.format(gguf=gguf_filename, system=system_message.strip())
    with open(out_path, "w") as f:
        f.write(text)
    return text


def merge_adapter(adapter_dir: str, out_dir: str, base_model: str = BASE_MODEL) -> str:
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(out_dir)
    return out_dir
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_export.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Document the GGUF conversion command** (append to `src/export_gguf.py` as a module docstring at the top of the file)

```python
"""Export a merged model to GGUF for Ollama.

After `merge_adapter(...)` produces `merged/`, convert to GGUF with llama.cpp:

    git clone https://github.com/ggerganov/llama.cpp
    pip install -r llama.cpp/requirements.txt
    python llama.cpp/convert_hf_to_gguf.py merged/ \\
        --outfile tsv3-smollm135-best.Q8_0.gguf --outtype q8_0

Then, on the machine running tinystory-vn / Ollama:

    ollama create tsv3-smollm135-best -f Modelfile
"""
```

- [ ] **Step 6: Commit**

```bash
git add src/export_gguf.py tests/test_export.py
git commit -m "feat: export — merge adapter and Ollama Modelfile"
```

---

### Task 10: Colab runner notebook

**Files:**
- Create: `notebooks/colab_runner.ipynb`

**Interfaces:**
- Consumes: all `src` modules via the CLI (`python -m src.train`) and the functions in `src.eval` / `src.run_judge`.
- Produces: an executable notebook that clones the repo, installs deps, sets secrets, runs the three arms, evals all four configs, and prints a results table. (Not unit-tested; deliverable is the notebook running end-to-end on an L4.)

- [ ] **Step 1: Create the notebook with these cells** (create `notebooks/colab_runner.ipynb` containing the following cells in order)

Cell 1 — setup:
```python
!git clone https://github.com/harryct229/tinystories_v3.git
%cd tinystories_v3
!pip install -q -r requirements.txt
import nltk; nltk.download("punkt")
```

Cell 2 — secrets (Colab):
```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
import wandb; wandb.login()
from huggingface_hub import login; login(os.environ["HF_TOKEN"])
```

Cell 3 — train the three arms (session name = arm; heartbeat prints keep it alive):
```python
!python -m src.train --arm A --push
!python -m src.train --arm B --push
!python -m src.train --arm C --push
```

Cell 4 — eval all four configs (base + A/B/C):
```python
import torch, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from src.arms import BASE_MODEL, get_arm
from src.data import load_eval_subset
from src.eval import run_eval

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
rows = list(load_eval_subset(500))

def load(arm_key):
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
    if arm_key == "base":
        return base
    return PeftModel.from_pretrained(base, f"artifacts/{get_arm(arm_key).name}")

results = {}
for key in ["base", "A", "B", "C"]:
    m = load(key)
    results[key] = run_eval(m, tok, rows, n_gen=100)
    del m; torch.cuda.empty_cache()
    print(key, {k: results[key][k] for k in ["perplexity","distinct_1","self_bleu","flesch"]})

json.dump({k: {kk: vv for kk, vv in v.items() if kk != "generations"}
           for k, v in results.items()}, open("results_auto.json", "w"), indent=2)
```

Cell 5 — judge (optional, if time allows):
```python
from src.run_judge import make_qwen_generate_fn, score_generations
gen_fn = make_qwen_generate_fn()
rows_req = [r["prompt"] for r in rows]
judge = {}
for key in ["base", "A", "B", "C"]:
    pairs = list(zip(results[key]["generations"][:50], rows_req[:50]))
    judge[key] = score_generations(pairs, gen_fn)
    print(key, judge[key])
json.dump(judge, open("results_judge.json", "w"), indent=2)
```

- [ ] **Step 2: Commit**

```bash
git add notebooks/colab_runner.ipynb
git commit -m "feat: Colab runner notebook (train + eval + judge)"
```

---

### Task 11: tinystory-vn registration snippet + README + REPORT

**Files:**
- Create: `README.md`
- Create: `REPORT.md`
- Create: `docs/tinystory_vn_models.json` (the two registry entries to paste)
- Test: `tests/test_registry.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `docs/tinystory_vn_models.json` — a JSON array of two model entries matching tinystory-vn's `config/models.json` schema (`id`, `name`, `ollama`, `kind`, `desc`).

- [ ] **Step 1: Write the failing test**

`tests/test_registry.py`:
```python
import json


def test_registry_entries_valid():
    data = json.load(open("docs/tinystory_vn_models.json"))
    ids = {e["id"] for e in data}
    assert {"tsv3-smollm135-base", "tsv3-smollm135-best"} <= ids
    kinds = {e["id"]: e["kind"] for e in data}
    assert kinds["tsv3-smollm135-base"] == "base"
    assert kinds["tsv3-smollm135-best"] == "finetuned"
    for e in data:
        assert set(e) >= {"id", "name", "ollama", "kind", "desc"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_registry.py -v`
Expected: FAIL with `FileNotFoundError: docs/tinystory_vn_models.json`.

- [ ] **Step 3: Create `docs/tinystory_vn_models.json`**

```json
[
  {
    "id": "tsv3-smollm135-base",
    "name": "SmolLM2-135M (base)",
    "ollama": "tsv3-smollm135-base",
    "kind": "base",
    "desc": "tinystories_v3: pretrained SmolLM2-135M, no fine-tune (before)"
  },
  {
    "id": "tsv3-smollm135-best",
    "name": "SmolLM2-135M LoRA (best)",
    "ollama": "tsv3-smollm135-best",
    "kind": "finetuned",
    "desc": "tinystories_v3: best LoRA adapter-placement config, TF1 fine-tuned (after)"
  }
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_registry.py -v`
Expected: PASS.

- [ ] **Step 5: Write `README.md`**

```markdown
# tinystories_v3

Fine-tune **SmolLM2-135M** on the **TF1-EN-3M** fable dataset with **LoRA**, studying *which
layers/modules to adapt* (adapter placement). Companion to [`tinystory-vn`](https://github.com/tungd/tinystory-vn),
which fine-tunes a 4B model — see [REPORT.md](REPORT.md) for the comparison.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env   # add HF_TOKEN and WANDB_API_KEY
pytest -q              # all logic unit-tested on CPU
```

## Train (Colab L4)
Open `notebooks/colab_runner.ipynb` and run cells top to bottom, or locally:
```bash
python -m src.train --arm A --push   # A: q,v all layers
python -m src.train --arm B --push   # B: q,v last-third layers
python -m src.train --arm C --push   # C: all-linear all layers
```
Metrics stream to W&B (project `tinystories_v3`); adapters push to `congthanh991/tsv3-smollm135-<arm>`.

## Evaluate
`run_eval` computes validation perplexity + Distinct/Self-BLEU/Flesch; `src/run_judge.py` adds the
4-axis Qwen judge. See the notebook's eval cells.

## Import into tinystory-vn (demo)
1. Merge + convert the base and best adapter to GGUF (see `src/export_gguf.py` docstring).
2. `ollama create tsv3-smollm135-base -f Modelfile.base` and `... -best -f Modelfile.best`.
3. Append the two entries in `docs/tinystory_vn_models.json` to tinystory-vn's `config/models.json`.
4. Use tinystory-vn Compare mode: our base vs best (before/after) and our 135M vs their Qwen-4B.
```

- [ ] **Step 6: Write `REPORT.md`** (template; fill the numbers after the Colab run)

```markdown
# tinystories_v3 — Report

## 1. Motivation
Can a **135M** model, adapted with LoRA, write coherent moral fables — and *where* should the
adapters go? We contrast with `tinystory-vn` (4B, full SFT+ORPO). See `docs/adr/0001`, `0002`.

## 2. Method
- Base: SmolLM2-135M (30 layers). Data: 50k TF1-EN-3M fables, 2 epochs, seq 512, conditional
  (prompt masked). LoRA r=16, α=32.
- Arms: **base** (floor), **A** q,v@all, **B** q,v@last-10, **C** all-linear@all.
- Eval: validation perplexity (primary) + Distinct-1/2, Self-BLEU, Flesch + 1 Qwen-7B judge (4 axes).

## 3. Results (fill from results_auto.json / results_judge.json)

| Config | Trainable % | Val PPL | Distinct-1 | Self-BLEU | Flesch | Judge overall |
|--------|-------------|---------|------------|-----------|--------|---------------|
| base   | —           |         |            |           |        |               |
| A      |             |         |            |           |        |               |
| B      |             |         |            |           |        |               |
| C      |             |         |            |           |        |               |

## 4. Findings
- **Which layers (A vs B):** … (does adapting only the last third recover most of the gain?)
- **Which modules (A vs C):** … (does adding MLP adapters help beyond attention q,v?)

## 5. Comparison vs tinystory-vn (different angles)
| Angle | tinystories_v3 (this) | tinystory-vn |
|-------|-----------------------|--------------|
| Base size | 135M | 4B (~30× larger) |
| Method | LoRA adapter-placement study | full SFT + ORPO |
| Research question | which layers/modules to adapt | app + evaluation methodology |
| Compute | 1 L4, minutes/run | larger |
| Delivery | GGUF adapters imported into their app | full FastAPI+React app |

## 6. Limitations
135M caps quality; single judge (no panel/κ); prompt-format mismatch when run inside tinystory-vn
(trained on TF1 wording). See `docs/adr/0003`, `0004`.
```

- [ ] **Step 7: Commit**

```bash
git add README.md REPORT.md docs/tinystory_vn_models.json tests/test_registry.py
git commit -m "docs: README, REPORT template, and tinystory-vn registry entries"
```

---

## Self-Review Notes

- **Spec coverage:** approach (Task 1,6), which-layers ablation (Task 1 arms + Task 6 train + Task 7 eval + REPORT §4), conditional masking (Task 2), perplexity + ref-free + judge (Tasks 3,7,8), heartbeat/session/W&B (Task 5,6,10), HF Hub push (Task 6), GGUF export + tinystory-vn import (Tasks 9,11), report + comparison (Task 11), ADRs (pre-existing). All covered.
- **Type consistency:** `build_example` shape `{input_ids, attention_mask, labels}` consumed identically in Tasks 6/7; `parse_scores`/`evaluate` used by Task 8; `Arm`/`to_lora_config` used by Tasks 6/9; `format_context` used by Tasks 2/7.
- **Placeholders:** REPORT.md result cells are intentionally filled after the run (data, not a plan gap); every code step contains complete code.
```
