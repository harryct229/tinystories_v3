# Deliver the demo via tinystory-vn (GGUF/Ollama), not a standalone app

**Context.** tinystories_v3 is training-only. The sibling project [`tinystory-vn`](../../../tinystory-vn)
already has a full fable app (FastAPI + React) with a **Compare mode** that puts two registry models
head-to-head, served through **Ollama** (`config/models.json` → `ollama` tag → GGUF). We want a demo
without rebuilding one.

**Decision.** Do not build our own app. Instead, export our models into tinystory-vn: **merge** the
LoRA adapter into SmolLM2-135M → **convert to GGUF** (llama.cpp; SmolLM2 is Llama-arch, 135M @ Q8_0)
→ ship a **Modelfile** → `ollama create` → add registry entries. We register **two** models: our
SmolLM2-135M **base** (`kind: base`) and our **best** ablation config (`kind: finetuned`), so their
Compare mode shows our before/after *and* our 135M vs their Qwen3-4B. No code changes to tinystory-vn.

**Why.** Reuses an existing, richer UI for free and makes the cross-project comparison literal and
live. The costs, both accepted under "keep it simple / doesn't need to work perfectly": (1) we must
maintain a merge→GGUF→Ollama export path (a script), and (2) a **prompt-format mismatch** — we train
on the TF1 dataset's exact `system_message`+`prompt`, but tinystory-vn sends its own wording, so a
brittle 135M model may score lower in their app than in our own eval. The `Modelfile` TEMPLATE
reproduces our training format to reduce, not eliminate, this gap.
