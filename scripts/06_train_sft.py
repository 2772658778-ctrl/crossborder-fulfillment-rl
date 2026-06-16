"""SFT training script using standard Trainer.

Usage:
    python scripts/06_train_sft.py [--smoke]

Flags:
    --smoke  Run a short smoke test (max_steps=5) instead of full training.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from crossborder_fulfillment_rl.config import load_yaml


def load_sft_dataset(path: str) -> Dataset:
    """Load SFT data from JSONL with 'messages' field."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (short training)")
    args = parser.parse_args()

    config = load_yaml("configs/sft.yaml")
    model_path = config["model"]["path"]
    train_config = config["train"]
    data_config = config["data"]

    # Override for smoke mode
    if args.smoke:
        train_config["max_steps"] = 5
        train_config["logging_steps"] = 1

    print(f"=== SFT Training {'(smoke)' if args.smoke else '(full)'} ===")
    print(f"Model: {model_path}")
    print(f"Data: {data_config['path']}")
    print(f"Output: {train_config['output_dir']}")
    print(f"Max steps: {train_config.get('max_steps', 'epoch-based')}")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Apply LoRA for memory efficiency
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Required for gradient_checkpointing + LoRA compatibility
    if train_config.get("gradient_checkpointing", False):
        model.enable_input_require_grads()

    # Load dataset
    dataset = load_sft_dataset(data_config["path"])
    print(f"Loaded {len(dataset)} SFT records")

    # Tokenize dataset
    def tokenize_function(examples):
        texts = []
        for messages in examples["messages"]:
            if isinstance(messages, str):
                messages = json.loads(messages)
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)
        return tokenizer(texts, truncation=True, max_length=data_config.get("max_seq_length", 2048), padding="max_length")

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
    print(f"Tokenized dataset: {len(tokenized_dataset)} records")

    # Configure training
    training_args = TrainingArguments(
        output_dir=train_config["output_dir"],
        max_steps=train_config.get("max_steps", -1),
        num_train_epochs=train_config.get("num_train_epochs", 3),
        per_device_train_batch_size=train_config["per_device_train_batch_size"],
        gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
        learning_rate=train_config["learning_rate"],
        logging_steps=train_config.get("logging_steps", 1),
        save_strategy="no",
        bf16=train_config.get("bf16", True),
        gradient_checkpointing=train_config.get("gradient_checkpointing", True),
        warmup_ratio=train_config.get("warmup_ratio", 0.1),
        lr_scheduler_type=train_config.get("lr_scheduler_type", "cosine"),
        report_to="none",
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # Train
    print("\n--- Training ---")
    trainer.train()

    # Save final checkpoint
    output_dir = Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Checkpoint saved to {output_dir}")

    print("\n=== Done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
