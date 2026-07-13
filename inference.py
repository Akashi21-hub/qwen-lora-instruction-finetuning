"""
inference.py
------------
Loads the base Qwen2.5-0.5B model + your trained LoRA adapter and
generates a response for a test instruction.
"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
ADAPTER_DIR = os.path.join(os.path.dirname(__file__), "output", "lora_adapter")


def build_prompt(instruction: str, context: str = "") -> str:
    if context:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{context}\n\n"
            f"### Response:\n"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def main():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    test_instructions = [
        "Explain the concept of photosynthesis in simple terms.",
        "Write a short poem about the ocean.",
        "What are three tips for staying productive while working from home?",
    ]

    for instruction in test_instructions:
        prompt = build_prompt(instruction)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        print("=" * 60)
        print(f"Instruction: {instruction}")
        print(f"Response: {generated.strip()}")

    print("=" * 60)


if __name__ == "__main__":
    main()
