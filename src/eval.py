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
        if n == 0:
            continue
        total_loss += out.loss.item() * n
        total_tokens += n
    return perplexity_from_stats(total_loss, total_tokens)


def generate_fables(model, tokenizer, rows, n=100, max_new_tokens=400, device=None):
    torch.manual_seed(42)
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
