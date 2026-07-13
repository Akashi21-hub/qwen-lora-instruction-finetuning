"""
app.py
------
A simple Gradio web UI for chatting with your fine-tuned Qwen2.5-0.5B
LoRA model. Loads the base model + adapter once at startup, then
serves an interactive chat-style interface in the browser.

Run with:
    python app.py

Then open the local URL it prints (usually http://127.0.0.1:7860).
"""

import os
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
ADAPTER_DIR = os.path.join(os.path.dirname(__file__), "output", "lora_adapter")

print("Loading model and adapter... (this happens once, at startup)")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

print("Model loaded. Launching UI...")


def build_prompt(instruction: str, context: str = "") -> str:
    if context.strip():
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{context}\n\n"
            f"### Response:\n"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def generate_response(instruction, context, temperature, max_new_tokens):
    if not instruction.strip():
        return "Please enter an instruction."

    prompt = build_prompt(instruction, context)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=float(temperature),
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return generated.strip()


with gr.Blocks(title="Qwen2.5-0.5B LoRA Fine-Tuned Demo") as demo:
    gr.Markdown(
        "# Qwen2.5-0.5B — LoRA Instruction Fine-Tuning Demo\n"
        "Enter an instruction (and optional extra context) to see how the "
        "fine-tuned model responds."
    )

    with gr.Row():
        with gr.Column():
            instruction_box = gr.Textbox(
                label="Instruction",
                placeholder="e.g. Explain the concept of photosynthesis in simple terms.",
                lines=3,
            )
            context_box = gr.Textbox(
                label="Additional Input (optional)",
                placeholder="Extra context for the instruction, if any.",
                lines=2,
            )
            temperature_slider = gr.Slider(
                minimum=0.1, maximum=1.5, value=0.7, step=0.1, label="Temperature"
            )
            max_tokens_slider = gr.Slider(
                minimum=32, maximum=512, value=200, step=8, label="Max new tokens"
            )
            submit_btn = gr.Button("Generate Response", variant="primary")

        with gr.Column():
            output_box = gr.Textbox(label="Model Response", lines=12)

    submit_btn.click(
        fn=generate_response,
        inputs=[instruction_box, context_box, temperature_slider, max_tokens_slider],
        outputs=output_box,
    )

    gr.Examples(
        examples=[
            ["Explain the concept of photosynthesis in simple terms.", ""],
            ["Write a short poem about the ocean.", ""],
            ["What are three tips for staying productive while working from home?", ""],
        ],
        inputs=[instruction_box, context_box],
    )

if __name__ == "__main__":
    demo.launch()
