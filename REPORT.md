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
