import json


def test_registry_entries_valid():
    data = json.load(open("docs/tinystory_vn_models.json"))
    ids = {e["id"] for e in data}
    assert {"tsv3-smollm135-base", "tsv3-smollm135-best"} <= ids
    kinds = {e["id"]: e["kind"] for e in data}
    assert kinds["tsv3-smollm135-base"] == "base"
    assert kinds["tsv3-smollm135-best"] == "finetuned"
    for e in data:
        assert set(e) >= {"id", "name", "ollama", "kind", "desc"}
