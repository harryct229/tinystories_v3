"""Export a merged model to GGUF for Ollama.

After `merge_adapter(...)` produces `merged/`, convert to GGUF with llama.cpp:

    git clone https://github.com/ggerganov/llama.cpp
    pip install -r llama.cpp/requirements.txt
    python llama.cpp/convert_hf_to_gguf.py merged/ \\
        --outfile tsv3-smollm135-best.Q8_0.gguf --outtype q8_0

Then, on the machine running tinystory-vn / Ollama:

    ollama create tsv3-smollm135-best -f Modelfile
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.arms import BASE_MODEL

MODELFILE_TEMPLATE = '''FROM ./{gguf}
TEMPLATE """{{{{ .System }}}}

{{{{ .Prompt }}}}

"""
SYSTEM """{system}"""
PARAMETER temperature 0.8
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.3
PARAMETER num_ctx 1024
PARAMETER stop "<|endoftext|>"
'''


def write_modelfile(gguf_filename: str, system_message: str, out_path: str) -> str:
    text = MODELFILE_TEMPLATE.format(gguf=gguf_filename, system=system_message.strip())
    with open(out_path, "w") as f:
        f.write(text)
    return text


def merge_adapter(adapter_dir: str, out_dir: str, base_model: str = BASE_MODEL) -> str:
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(out_dir)
    return out_dir
