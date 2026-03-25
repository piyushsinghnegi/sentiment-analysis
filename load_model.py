import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_NAME = "HuggingFaceTB/SmolLM2-1.7B"
LOCAL_MODEL_PATH = Path("models/smollm2")


def is_model_present(path):
    required_files = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ]

    model_files = [
        "model.safetensors",
        "pytorch_model.bin"
    ]

    files_present = all((path / f).exists() for f in required_files)
    model_present = any((path / f).exists() for f in model_files)

    return files_present and model_present


def download_and_save():
    LOCAL_MODEL_PATH.mkdir(parents=True, exist_ok=True)

    if is_model_present(LOCAL_MODEL_PATH):
        print(f"Model already exists at: {LOCAL_MODEL_PATH.resolve()}")
        return

    print("Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(LOCAL_MODEL_PATH)

    print("Downloading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        use_safetensors=True
    )
    model.save_pretrained(LOCAL_MODEL_PATH)

    print(f"Model saved at: {LOCAL_MODEL_PATH.resolve()}")


if __name__ == "__main__":
    download_and_save()