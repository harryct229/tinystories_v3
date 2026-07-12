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
Metrics stream to W&B (project `tinystories_v3`); adapters push to `congthanh991/tsv3-smollm135-<arm.name>` (where `<arm.name>` is `A-qv-all`, `B-qv-last3`, or `C-alllinear`).

## Evaluate
`run_eval` computes validation perplexity + Distinct/Self-BLEU/Flesch; `src/run_judge.py` adds the
4-axis Qwen judge. See the notebook's eval cells.

## Import into tinystory-vn (demo)
1. Merge + convert the base and best adapter to GGUF (see `src/export_gguf.py` docstring).
2. `ollama create tsv3-smollm135-base -f Modelfile.base` and `... -best -f Modelfile.best`.
3. Append the two entries in `docs/tinystory_vn_models.json` to tinystory-vn's `config/models.json`.
4. Use tinystory-vn Compare mode: our base vs best (before/after) and our 135M vs their Qwen-4B.
