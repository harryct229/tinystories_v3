# tinystories_v3 — Report

## 1. Motivation
Can a **135M** model, adapted with LoRA, write coherent moral fables — and *where* should the
adapters go? We contrast with `tinystory-vn` (4B, full SFT+ORPO). See `docs/adr/0001`, `0002`.

## 2. Method
- Base: SmolLM2-135M (30 layers). Data: 50k TF1-EN-3M fables, 2 epochs, seq 512, conditional
  (prompt masked). LoRA r=16, α=32.
- Arms: **base** (floor), **A** q,v@all, **B** q,v@last-10, **C** all-linear@all.
- Eval: validation perplexity (primary) + Distinct-1/2, Self-BLEU, Flesch + 1 Qwen-7B judge (4 axes).

## 3. Results

Eval on a fixed 500-row held-out sample (`validation`, seed 42). Perplexity is the primary metric
(teacher-forced, loss on fable tokens only; identical masking across arms). Generation for the
reference-free metrics used sampling (temp 0.8, top-p 0.9, rep-penalty 1.3), 100 fables/arm.
"Adapted params" are the LoRA parameter counts implied by the config (r=16), against a ~135M base.

| Config | Adapted params (r=16) | **Val PPL ↓** | Distinct-1 | Distinct-2 | Self-BLEU | Flesch |
|--------|-----------------------|---------------|------------|------------|-----------|--------|
| **base** (no FT) | 0        | 9.52 | 0.557 | 0.971 | 0.007 | −66.2 |
| **A** — q,v @ all 30 layers      | ~0.9M (~0.68%) | 4.82 | 0.188 | 0.716 | 0.176 | **57.7** |
| **B** — q,v @ last-10 layers     | ~0.3M (~0.23%) | 5.46 | 0.190 | 0.739 | 0.171 | 51.1 |
| **C** — all-7-linear @ all 30    | ~4.9M (~3.5%)  | **3.84** | **0.210** | 0.728 | 0.191 | 52.8 |

Ranking by perplexity: **C (3.84) < A (4.82) < B (5.46) ≪ base (9.52)**. The 4-axis LLM-judge column
is not yet run (stretch goal — see §6).

## 4. Findings
- **Fine-tuning works, dramatically.** The base model cannot follow the fable prompt (Flesch −66 =
  effectively unreadable, PPL 9.5); every LoRA config produces readable children's fables
  (Flesch +51…+58, PPL < 5.5). Its high Distinct-1/low Self-BLEU are the signature of *random*
  text, not quality.
- **Which layers (A vs B):** adapting **all 30 layers beats only the last third** (PPL 4.82 vs 5.46).
  Layer coverage helps — but B recovers ~85% of A's perplexity improvement over base while adapting
  **⅓ as many layers (~0.3M vs ~0.9M params)**, so restricting to later layers is a defensible
  efficiency trade, not a free lunch.
- **Which modules (A vs C):** adapting **all seven linear projections crushes attention-q,v-only**
  (PPL 3.84 vs 4.82, ~20% lower). Adding the **MLP** adapters (gate/up/down) is where the biggest gain
  comes from — module *breadth* matters more here than layer *depth*. **C is the best config** and is
  the one exported as `tsv3-smollm135-best`.
- Trade-off nuance: C wins decisively on perplexity and lexical richness (Distinct-1 0.210), while A
  scores highest on Flesch readability (57.7). For the pedagogical target, C's stronger modelling is
  the headline; A is a lighter runner-up.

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
