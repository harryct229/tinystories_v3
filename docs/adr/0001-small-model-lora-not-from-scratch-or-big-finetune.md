# Fine-tune SmolLM2-135M with LoRA, not train-from-scratch or big-model fine-tune

**Context.** tinystories_v3 must generate English moral fables from TF1-EN-3M for a time-boxed
university course, and must stake out a *different angle* from the sibling project
[`tinystory-vn`](../../../tinystory-vn), which full-fine-tunes a **4B** model (Qwen3-4B, SFT + ORPO)
and centers on the application + evaluation methodology.

**Decision.** We start from a small **pretrained** model, **SmolLM2-135M (base)**, and adapt it with
**LoRA**. We deliberately reject (a) training a model from scratch (the literal TinyStories setup)
and (b) matching tinystory-vn's model weight class.

**Why.** (1) A ~30× smaller base than tinystory-vn makes *model size / adaptation efficiency* our
distinct comparison axis. (2) A pretrained base converges in minutes on a single Colab L4, so we can
afford a **multi-arm ablation** — impossible under our time budget if training from scratch. (3)
SmolLM2's Llama-style separate q/k/v/o + gate/up/down projections make the adapter-placement study
(see [ADR-0002](0002-lora-adapter-placement-as-the-contribution.md)) clean; GPT-2's fused `c_attn`
would not. The cost: 135M caps absolute quality well below a 4B model — acceptable, since our claim is
about *placement efficiency*, not beating a big model.
