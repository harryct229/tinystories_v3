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
