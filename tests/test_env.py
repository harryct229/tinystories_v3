from src.env import load_env


def test_load_env_reads_keys(tmp_path):
    env = tmp_path / ".env"
    env.write_text("HF_TOKEN=hf_abc\nWANDB_API_KEY=wb_xyz\n")
    out = load_env(str(env))
    assert out["HF_TOKEN"] == "hf_abc"
    assert out["WANDB_API_KEY"] == "wb_xyz"
