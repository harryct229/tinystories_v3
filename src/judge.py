import json
import re

AXES = ["grammar", "creativity", "moral_clarity", "prompt_adherence"]


def build_judge_prompt(story: str, prompt: str) -> str:
    return (
        "You are a strict judge of children's fables. Given the REQUEST and the STORY, "
        "rate the STORY from 1 to 10 on four axes: grammar, creativity, moral clarity, "
        "prompt adherence. For EACH axis return an object with an integer \"score\" (1-10) "
        "and a short \"reason\" (one sentence, citing specific evidence quoted from the STORY). "
        "Respond ONLY with a JSON object using keys "
        '"grammar","creativity","moral_clarity","prompt_adherence".\n\n'
        f"REQUEST:\n{prompt}\n\nSTORY:\n{story}\n\nJSON:"
    )


def _extract_json(raw: str) -> dict:
    start = raw.find("{")
    if start == -1:
        return {}
    depth, in_str, esc = 0, False, False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start : i + 1])
                except json.JSONDecodeError:
                    return {}
    return {}


def _axis_from_json(data: dict, axis: str) -> tuple[int, str]:
    v = data.get(axis)
    if isinstance(v, dict):
        reason = str(v.get("reason", "")).strip()
        raw_score = v.get("score", 0)
    else:
        reason = ""
        raw_score = v if v is not None else 0
    try:
        score = int(raw_score)
    except (TypeError, ValueError):
        score = 0
    return score, reason


def _axis_from_regex(raw: str, axis: str) -> tuple[int, str]:
    score, reason = 0, ""
    m_score = re.search(rf'"{axis}"\s*:\s*\{{[^{{}}]*?"score"\s*:\s*(\d+)', raw, re.S)
    if m_score:
        score = int(m_score.group(1))
    else:
        m_flat = re.search(rf'"{axis}"\s*:\s*(\d+)', raw)
        if m_flat:
            score = int(m_flat.group(1))
    m_reason = re.search(
        rf'"{axis}"\s*:\s*\{{[^{{}}]*?"reason"\s*:\s*"((?:\\.|[^"\\])*)"', raw, re.S
    )
    if m_reason:
        reason = m_reason.group(1).strip()
    return score, reason


def parse_scores(raw: str) -> dict:
    data = _extract_json(raw)
    out, rationale = {}, {}
    for a in AXES:
        score, reason = _axis_from_json(data, a)
        if score == 0 or not reason:
            r_score, r_reason = _axis_from_regex(raw, a)
            if score == 0:
                score = r_score
            if not reason:
                reason = r_reason
        out[a] = score
        if reason:
            rationale[a] = reason
    out["overall"] = round(sum(out[a] for a in AXES) / len(AXES), 2)
    out["rationale"] = rationale
    return out


def evaluate(story: str, prompt: str, generate_fn) -> dict:
    raw = generate_fn(build_judge_prompt(story, prompt))
    return parse_scores(raw)
