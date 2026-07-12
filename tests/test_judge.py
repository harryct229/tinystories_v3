from src.judge import AXES, build_judge_prompt, parse_scores, evaluate


def test_build_judge_prompt_contains_story_and_request():
    p = build_judge_prompt("a story", "a request")
    assert "a story" in p and "a request" in p


def test_parse_scores_nested_shape():
    raw = (
        '{"grammar": {"score": 9, "reason": "clean"}, '
        '"creativity": {"score": 7, "reason": "ok"}, '
        '"moral_clarity": {"score": 8, "reason": "clear"}, '
        '"prompt_adherence": {"score": 10, "reason": "all slots"}}'
    )
    out = parse_scores(raw)
    assert out["grammar"] == 9 and out["prompt_adherence"] == 10
    assert out["overall"] == round((9 + 7 + 8 + 10) / 4, 2)
    assert out["rationale"]["grammar"] == "clean"


def test_parse_scores_flat_shape():
    raw = '{"grammar": 6, "creativity": 6, "moral_clarity": 6, "prompt_adherence": 6}'
    out = parse_scores(raw)
    assert all(out[a] == 6 for a in AXES)
    assert out["overall"] == 6.0


def test_parse_scores_missing_axis_defaults_zero():
    raw = '{"grammar": {"score": 5, "reason": "x"}}'
    out = parse_scores(raw)
    assert out["grammar"] == 5
    assert out["creativity"] == 0


def test_evaluate_uses_injected_generate():
    fake = '{"grammar": 8, "creativity": 8, "moral_clarity": 8, "prompt_adherence": 8}'
    out = evaluate("story", "req", generate_fn=lambda p: fake)
    assert out["overall"] == 8.0


def test_score_generations_averages_axes():
    from src.run_judge import score_generations

    fake = '{"grammar": 8, "creativity": 6, "moral_clarity": 10, "prompt_adherence": 4}'
    pairs = [("s1", "r1"), ("s2", "r2")]
    out = score_generations(pairs, generate_fn=lambda p: fake)
    assert out["grammar"] == 8.0
    assert out["overall"] == round((8 + 6 + 10 + 4) / 4, 2)
    assert out["n"] == 2
