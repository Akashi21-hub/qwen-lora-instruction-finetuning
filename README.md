# Qwen2.5-0.5B Instruction Fine-Tuning with LoRA

An instruction fine-tuning pipeline for `Qwen/Qwen2.5-0.5B` using Hugging Face
Transformers + PEFT (LoRA). Fine-tunes only ~0.1–0.5% of the model's
parameters by injecting low-rank adapters into the attention layers.

## Project structure

```
qwen-lora-finetune/
├── requirements.txt
├── data_prep.py      # loads + formats + splits the dataset
├── train.py           # tokenizes, applies LoRA, trains
├── inference.py        # loads adapter, runs test generations
├── data/                # created by data_prep.py
│   ├── train.json
│   └── val.json
└── output/
    └── lora_adapter/    # created by train.py — the trained weights
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is strongly recommended (even a small one — 0.5B is a tiny model), but
CPU works too if you're just testing the pipeline on a handful of examples.

## Step 1 — Prepare the data

```bash
python data_prep.py
```

This pulls a slice of the Alpaca instruction dataset, formats each example
into an `### Instruction / ### Input / ### Response` prompt template, and
writes a 90/10 train/val split to `data/train.json` and `data/val.json`.

**To use your own data**, replace `load_my_dataset()` in `data_prep.py` with
a loader for your file, e.g.:

```python
raw = load_dataset("json", data_files="my_data.json")["train"]
```

as long as each row has `instruction`, `input` (optional), and `output`
fields, everything downstream just works.

## Step 2 — Fine-tune

```bash
python train.py
```

What happens here:

1. Loads `Qwen2.5-0.5B` and its tokenizer.
2. Wraps the model with a `LoraConfig` targeting the `q_proj` and `v_proj`
   attention projection matrices (`r=16`, `alpha=32`) — this is what keeps
   the trainable parameter count small.
3. Tokenizes every example into `input_ids`, `attention_mask`, and `labels`.
4. Trains with Hugging Face's `Trainer`.
5. Saves the resulting LoRA adapter to `output/lora_adapter/` (a few MB,
   not a full model copy).

### The bug you'll likely hit — and the fix that's already in here

Training with `Trainer` will fail (or silently produce zero/garbage loss) if
your tokenized dataset doesn't have a `labels` column — `Trainer` needs
`labels` to compute the loss, and simply tokenizing prompt+response text
only gives you `input_ids` and `attention_mask`.

`train.py` fixes this explicitly in `tokenize_function`:

```python
input_ids = prompt_ids + response_ids
labels = [-100] * len(prompt_ids) + response_ids
```

Two things happen here:
- `labels` is added as its own column, so `Trainer` has what it needs.
- The prompt portion of `labels` is set to `-100` (Hugging Face's
  "ignore this token" index), so the loss is only computed on the
  **response** tokens — the model isn't penalized for not "predicting"
  the instruction it was given.

There's also an assertion right before training starts:

```python
assert "labels" in train_dataset.column_names
```

so if this regresses again (e.g. after changing `remove_columns`), you get
a clear error instead of a confusing downstream failure.

## Step 3 — Try it out

```bash
python inference.py
```

Loads the base model + your adapter together via `PeftModel.from_pretrained`
and runs a few sample instructions through it.

## Notes / things you can tune

- **LoRA rank/alpha** (`r`, `lora_alpha` in `train.py`): higher rank = more
  trainable parameters = more capacity, but slower and more prone to
  overfitting on small datasets. `r=16` is a reasonable default for this
  model size.
- **target_modules**: currently `["q_proj", "v_proj"]`. You can extend this
  to `["q_proj", "k_proj", "v_proj", "o_proj"]` for more capacity at the
  cost of more trainable parameters.
- **MAX_LENGTH**: truncates long examples at 512 tokens — raise this if your
  responses are longer, at the cost of more memory.
- **Merging the adapter**: if you want a single standalone model instead of
  base+adapter, after loading with `PeftModel` you can call
  `model.merge_and_unload()` and then `save_pretrained()`.
