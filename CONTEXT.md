# CONTEXT — tinystories_v3

Glossary of the project's domain vocabulary. A university Generative-AI course project that
fine-tunes a **small** pretrained language model to generate English **moral fables**, contrasted
against the sibling project [`tinystory-vn`](../tinystory-vn) which fine-tunes a **large** (4B) model.
No implementation details live here — this file is a glossary only.

## Target output

**Fable**:
A short English moral story for young children (~4–7 yrs), built from the six-slot narrative
scaffold, ending in an explicit moral. This is the target writing style.
_Avoid_: story, tale, fairy tale.

**Fairy tale**:
A long, ornate, multi-episode story (Grimm/Andersen style). Explicitly **NOT** the target style —
named only to exclude it.

## Dataset vocabulary (TF1-EN-3M)

**TF1-EN-3M**:
The source dataset `klusai/ds-tf1-en-3m` — 3M synthetic fables (2.8M train / 100K val / 100K test),
each a `prompt` → `fable` pair plus generation metadata. From Nadás et al. 2025 (arXiv:2504.20605).

**Six-slot scaffold**:
The *conceptual* fable structure from the paper: Character → Trait → Setting → Conflict → Resolution
→ Moral. In the dataset's actual `prompt` text this is **rendered as five labeled slots** —
**Main Character** (character+trait folded together, e.g. "a clever skunk"), **Setting**,
**Challenge** (=conflict), **Outcome** (=resolution), **Teaching** (=moral) — followed by fixed
style constraints and "around 250 words". These five labels are also the demo's input fields.
_Avoid_: "narrative structure" used loosely.

**system_message** / **prompt** / **fable** (columns):
`system_message` = a fixed instruction framing the model as a fable writer (defines age groups A–E);
reused verbatim. `prompt` = the structured five-slot instruction. `fable` = the target story text.
Training input = `system_message` + `prompt`; training target = `fable`.

## Models

**Base model**:
The tiny **pretrained** LM we start from: **SmolLM2-135M** (base, non-instruct), before any
fine-tuning. Serves as the "before" comparison point. Llama-style, separate q/k/v/o + gate/up/down
projections — chosen so the adapter-placement ablation is clean.

**Fine-tuned model**:
The base model after LoRA fine-tuning on TF1-EN-3M. The "after" comparison point.

**LoRA adapter placement** — *the academic contribution*:
The decision of **which** modules/layers of the base model receive LoRA adapters (e.g. attention
q/v only vs all linear; early vs late layers) and at what rank. The project's central question is
justifying this placement via a small ablation. "Which layers to add" always means this.
_Avoid_: "adding layers" (we do not append new transformer blocks).

## Evaluation

**Evaluation axes**:
The four quality axes from the TF1 paper, scored 1–10 by an LLM-as-judge: **Grammar**, **Creativity**,
**Moral Clarity**, **Prompt Adherence**. (Reference-free metrics — perplexity, Distinct-n, Self-BLEU,
Flesch — may supplement.) Reused rather than reinvented.
