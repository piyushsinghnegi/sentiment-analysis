import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from pathlib import Path


MODEL_PATH = Path("models/smollm2")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        device_map="cpu"
    )

    return tokenizer, model


def build_prompt(text):
    return f"""
        You are an expert sentiment analysis system.

        Rules:
        - Return overall sentiment: Positive / Negative / Mixed
        - Extract ONLY explicitly mentioned aspects
        - Provide explanation
        - Output strictly in JSON

        Examples:

        Input: "Battery is great but camera is bad"
        Output:
        {{
        "sentiment": "Mixed",
        "aspects": {{
            "battery": "Positive",
            "camera": "Negative"
        }},
        "explanation": "Positive sentiment for battery, negative for camera"
        }}
        ### END ###

        Input: "Service was slow but staff was polite"
        Output:
        {{
        "sentiment": "Mixed",
        "aspects": {{
            "service": "Negative",
            "staff": "Positive"
        }},
        "explanation": "Negative sentiment due to slow service, positive due to polite staff"
        }}
        ### END ###

        Now analyze the following input:

        Input: "{text}"
        Output: 
    """


def run_inference(text, tokenizer, model):
    prompt = build_prompt(text)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_config = GenerationConfig(
        max_new_tokens=150,
        temperature=0.2,
        do_sample=True,
        top_p=0.9,
        pad_token_id=model.config.eos_token_id
    )

    outputs = model.generate(
        **inputs,
        generation_config=gen_config
    )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

    decoded = decoded.split("### END ###")[2].strip()

    return decoded


if __name__ == "__main__":
    tokenizer, model = load_model()

    test_text = input("Enter text for infrence (Enter for default)") or "You are amazing person."

    output = run_inference(test_text, tokenizer, model)

    print("\n===== MODEL OUTPUT =====")
    print(output)