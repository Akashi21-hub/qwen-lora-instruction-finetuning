"""
data_prep.py
------------
Prepares an instruction-response dataset for fine-tuning.

By default this loads a small slice of the Alpaca-style dataset
(tatsu-lab/alpaca) from Hugging Face Hub. Swap `load_my_dataset()`
with your own loader if you have a custom JSON/CSV file — just make
sure the output has 'instruction', 'input', and 'output' fields
(or edit `format_example` below to match your schema).

Output:
    data/train.json
    data/val.json
"""

import json
import os
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def format_example(example: dict) -> dict:
    """
    Turn a raw instruction/input/output row into a single training
    example with a 'prompt' and a 'response' field. This keeps the
    prompt-construction logic in one place so it's easy to change
    later without touching the tokenizer code.
    """
    instruction = example.get("instruction", "").strip()
    context = example.get("input", "").strip()

    if context:
        prompt = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{context}\n\n"
            f"### Response:\n"
        )
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

    response = example.get("output", "").strip()

    return {"prompt": prompt, "response": response}


def load_my_dataset(n_samples: int = 2000):
    """
    Loads a subset of tatsu-lab/alpaca. Replace this function if you
    want to load your own JSON/CSV file instead, e.g.:

        raw = load_dataset("json", data_files="my_data.json")["train"]
    """
    raw = load_dataset("tatsu-lab/alpaca", split=f"train[:{n_samples}]")
    return raw


def main():
    raw = load_my_dataset(n_samples=2000)

    formatted = [format_example(ex) for ex in raw]

    # Drop any examples with empty prompt or response — these would
    # otherwise produce degenerate training signal.
    formatted = [ex for ex in formatted if ex["prompt"] and ex["response"]]

    # 90/10 train/val split
    split_idx = int(len(formatted) * 0.9)
    train_data = formatted[:split_idx]
    val_data = formatted[split_idx:]

    with open(os.path.join(DATA_DIR, "train.json"), "w") as f:
        json.dump(train_data, f, indent=2)

    with open(os.path.join(DATA_DIR, "val.json"), "w") as f:
        json.dump(val_data, f, indent=2)

    print(f"Saved {len(train_data)} training examples -> data/train.json")
    print(f"Saved {len(val_data)} validation examples -> data/val.json")


if __name__ == "__main__":
    main()
