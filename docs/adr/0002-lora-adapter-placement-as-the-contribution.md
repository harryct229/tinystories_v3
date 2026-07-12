# LoRA adapter placement (which layers/modules) is the academic contribution

**Context.** The project needs a focused, defensible research question that fits one Colab L4 and a
short timeline. "Which layers to add to our model" (from the brief) is, precisely, a **LoRA
adapter-placement** question on the pretrained SmolLM2-135M base (see [ADR-0001](0001-small-model-lora-not-from-scratch-or-big-finetune.md)).
We do **not** append new transformer blocks; "add" means "insert LoRA adapters into existing modules."

**Decision.** Run a four-config study on one fixed 50k-fable subset (2 epochs, rank r=16 fixed):

| Config | Adapters on | Answers |
|---|---|---|
| **base** | none (no fine-tune) | reference floor |
| **A** | q_proj, v_proj — **all** layers | — |
| **B** | q_proj, v_proj — **last third** of layers | A vs B → *which layers* |
| **C** | all 7 linear projections — **all** layers | A vs C → *which modules* |

Compare by validation **perplexity** (primary) + reference-free metrics + a single local LLM judge on
4 axes (see [ADR-0003](0003-simplified-evaluation-single-judge.md)).

**Why.** Two clean one-factor contrasts (layer *depth*: A vs B; module *breadth*: A vs C) directly
answer the brief's "which layers/modules and why" while keeping the run count to four. Rank is held
fixed to isolate *placement* as the sole variable. This is exactly the axis tinystory-vn never
explores. The cost: no rank sweep and no full interaction grid — a deliberate scope cut for time.
