"""
train.py
--------
Instruction fine-tunes Qwen2.5-0.5B using LoRA (via PEFT) on the
dataset produced by data_prep.py.

Key fix baked in here: the raw dataset only has 'prompt' and
'response' text fields. Hugging Face's Trainer computes loss from a
`labels` column — if it's missing, training fails with a KeyError /
the model silently gets no loss signal. `tokenize_function` below
builds `input_ids`, `attention_mask`, AND `labels` explicitly, and
masks out the prompt tokens in `labels` with -100 so the model is
only trained to predict the response, not the instruction text.
"""

import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
MAX_LENGTH = 512


def load_json_dataset(path: str) -> Dataset:
    with open(path, "r") as f:
        rows = json.load(f)
    return Dataset.from_list(rows)


def build_tokenize_function(tokenizer):
    """
    Returns a function that tokenizes a single example into
    input_ids / attention_mask / labels.

    labels = input_ids everywhere EXCEPT the prompt portion, which is
    set to -100 (Hugging Face's ignore_index) so loss is only
    computed over the response tokens.
    """

    def tokenize_function(example):
        prompt = example["prompt"]
        response = example["response"] + tokenizer.eos_token

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]

        input_ids = prompt_ids + response_ids
        input_ids = input_ids[:MAX_LENGTH]

        # Mask prompt tokens so loss is only computed on the response
        labels = [-100] * len(prompt_ids) + response_ids
        labels = labels[:MAX_LENGTH]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return tokenize_function


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading tokenizer and model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # ---- LoRA setup ----
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],  # attention query/value projections
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- Dataset ----
    train_dataset = load_json_dataset(os.path.join(DATA_DIR, "train.json"))
    val_dataset = load_json_dataset(os.path.join(DATA_DIR, "val.json"))

    tokenize_fn = build_tokenize_function(tokenizer)

    train_dataset = train_dataset.map(
        tokenize_fn, remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        tokenize_fn, remove_columns=val_dataset.column_names
    )

    # Sanity check: confirm 'labels' made it into the dataset before
    # handing off to Trainer. This is the exact check that would have
    # caught the missing-labels bug early.
    assert "labels" in train_dataset.column_names, (
        "Tokenized dataset is missing 'labels' — Trainer cannot compute "
        "loss without it."
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
    )

    # ---- Training arguments ----
    training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    # Save the LoRA adapter (small — just the trained delta weights)
    model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
    print(f"Done. LoRA adapter saved to {OUTPUT_DIR}/lora_adapter")


if __name__ == "__main__":
    main()
