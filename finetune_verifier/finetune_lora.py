#!/usr/bin/env python3
"""
finetune_lora.py -- LoRA fine-tune Qwen2.5-Coder as a binary code
vulnerability classifier, on the data prepare_data.py produces.

Honesty check before you trust this: the training mechanics (data
loading, tokenization, LoRA attaching to Qwen2ForSequenceClassification,
one real forward+backward step) were smoke-tested on a CPU here with a
handful of real examples -- that part works. The TPU path specifically
(torch_xla device placement, multi-core launch) was NOT tested, because
this session has no TPU to test it on. Run it, watch the first few
steps, and apply the same three questions as the rest of this repo's
checklist.py: did the loss actually move, does `trainer.evaluate()`
give a number you believe, and can you explain why to someone else.

Usage (inside a Colab TPU runtime):
    !pip install -q transformers peft datasets accelerate torch_xla huggingface_hub
    python prepare_data.py --out ./data
    python finetune_lora.py --data ./data
"""

from __future__ import annotations

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B"  # smaller variant: keep this tractable on a single TPU core
MAX_LENGTH = 512


def get_device() -> str:
    try:
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
        print(f"[finetune] using TPU via torch_xla: {device}")
        return device
    except ImportError:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[finetune] torch_xla not available, falling back to: {device}")
        return device


def build_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # verified to exist on Qwen2 architecture
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return tokenizer, model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./data", help="directory with train.jsonl / validation.jsonl from prepare_data.py")
    parser.add_argument("--out", default="./qwen25coder-vuln-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=-1, help="set a small number (e.g. 5) for a smoke test")
    args = parser.parse_args()

    get_device()  # just logs which backend is active; Trainer/accelerate picks the device itself

    raw = load_dataset("json", data_files={
        "train": f"{args.data}/train.jsonl",
        "validation": f"{args.data}/validation.jsonl",
    })
    print(f"[finetune] loaded splits: { {k: len(v) for k, v in raw.items()} }")

    tokenizer, model = build_model()

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    tokenized = raw.map(tokenize, batched=True, remove_columns=[c for c in raw["train"].column_names if c not in ("label",)])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    train_args = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=2e-4,
        logging_steps=10,
        eval_strategy="epoch" if args.max_steps == -1 else "no",
        save_strategy="epoch" if args.max_steps == -1 else "no",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    trainer.train()
    print("[finetune] final eval:", trainer.evaluate())

    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"[finetune] LoRA adapter saved to {args.out}")


if __name__ == "__main__":
    main()
