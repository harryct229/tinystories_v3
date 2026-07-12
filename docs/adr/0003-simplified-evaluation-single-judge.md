# Simplified evaluation: perplexity-primary + one local judge, not the paper's 3-judge panel

**Context.** The TF1-EN-3M paper (and tinystory-vn) evaluate with a **3-judge LLM panel** from
different model families plus inter-judge agreement (Cohen's κ / Kendall's τ). Our `.env` has only
`HF_TOKEN` and `WANDB_API_KEY` — no commercial judge API — and we are time-boxed.

**Decision.** Rank the four configs by validation **perplexity** as the *primary* metric (fair across
arms: identical base + tokenizer), supplemented by reference-free metrics (Distinct-1/2, Self-BLEU,
Flesch Reading Ease) and a **single** local LLM judge (Qwen2.5-7B-Instruct, 4-bit on the same L4)
scoring ~50 generations/arm on the paper's four axes (Grammar, Creativity, Moral Clarity, Prompt
Adherence). Auto-metrics ship first; the judge is added if time allows.

**Why.** Perplexity is the natural, API-free, directly-comparable signal for an adapter-*placement*
ablation and alone supports the "which layers/modules learn best" claim. A single judge unlocks the
four quality axes (making the tinystory-vn comparison meaningful) at a fraction of the panel's cost.
The cost: no cross-judge agreement statistics and known single-judge self-preference bias — we report
judge scores as indicative, not definitive, and lean on perplexity for the headline finding.
