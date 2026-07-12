from transformers import AutoTokenizer

from src.arms import BASE_MODEL
from src.data import format_context, build_example

TOK = AutoTokenizer.from_pretrained(BASE_MODEL)

ROW = {
    "system_message": "You are a fable writer.",
    "prompt": "Create a fable.\n- Main Character: a clever skunk",
    "fable": "Once upon a time a skunk learned to share.",
}


def test_format_context_joins_system_and_prompt():
    ctx = format_context(ROW)
    assert ctx == "You are a fable writer.\n\nCreate a fable.\n- Main Character: a clever skunk\n\n"


def test_build_example_masks_context_tokens():
    ex = build_example(ROW, TOK, max_len=512)
    ctx_len = len(TOK(format_context(ROW))["input_ids"])
    # every context-position label is masked
    assert ex["labels"][:ctx_len] == [-100] * ctx_len
    # at least one target position is not masked
    assert any(l != -100 for l in ex["labels"][ctx_len:])
    # input_ids, labels, attention_mask same length
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])


def test_build_example_ends_with_eos_on_target():
    ex = build_example(ROW, TOK, max_len=512)
    assert ex["input_ids"][-1] == TOK.eos_token_id
    assert ex["labels"][-1] == TOK.eos_token_id


def test_build_example_respects_max_len():
    ex = build_example(ROW, TOK, max_len=8)
    assert len(ex["input_ids"]) == 8
