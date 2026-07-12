import os

from dotenv import load_dotenv


def load_env(path: str = ".env") -> dict:
    """Load HF_TOKEN and WANDB_API_KEY from a .env file into os.environ."""
    load_dotenv(path, override=False)
    return {
        "HF_TOKEN": os.environ.get("HF_TOKEN"),
        "WANDB_API_KEY": os.environ.get("WANDB_API_KEY"),
    }
