"""Training pipeline for strategy LLM fine-tuning with LoRA."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import unsloth  # noqa: F401 — must be imported before transformers/trl

import torch
import yaml
from datasets import Dataset
from transformers import set_seed
from trl import SFTConfig, SFTTrainer


def load_config(path: str | Path) -> dict[str, Any]:
    """Load training configuration from YAML file.

    Args:
        path: Path to the config YAML file.

    Returns:
        Configuration dictionary.
    """
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {path}") from None


def next_experiment_id(output_dir: str | Path) -> int:
    """Determine the next experiment ID by scanning existing directories.

    Args:
        output_dir: Base output directory containing exp_* folders.

    Returns:
        Next experiment number.
    """
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return 1

    existing = []
    for d in output_dir.iterdir():
        if d.is_dir():
            match = re.match(r"exp_(\d+)", d.name)
            if match:
                existing.append(int(match.group(1)))

    return max(existing, default=0) + 1


def load_jsonl(
    path: str | Path, tokenizer: Any, max_seq_length: int,
) -> Dataset:
    """Load a JSONL file with pre-tokenized input_ids and attention_mask.

    Pre-tokenizes all samples upfront so the dataloader only needs to
    pad and collate tensors — eliminates per-batch CPU tokenization overhead.

    Args:
        path: Path to the JSONL file.
        tokenizer: Tokenizer with apply_chat_template method.
        max_seq_length: Maximum sequence length for truncation.

    Returns:
        HuggingFace Dataset with 'input_ids' and 'attention_mask' columns.
    """
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            text = tokenizer.apply_chat_template(
                data["messages"], tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
        return_tensors=None,
    )
    records = [
        {"input_ids": ids, "attention_mask": mask}
        for ids, mask in zip(tokenized["input_ids"], tokenized["attention_mask"])
    ]
    return Dataset.from_list(records)


def load_model_and_tokenizer(
    config: dict[str, Any],
) -> tuple[Any, Any]:
    """Load model and tokenizer, with Unsloth or transformers fallback.

    Args:
        config: Full training config dict.

    Returns:
        Tuple of (model, tokenizer).
    """
    model_cfg = config["model"]
    lora_cfg = config["lora"]
    model_name = model_cfg["name"]
    max_seq_length = model_cfg["max_seq_length"]
    load_in_4bit = model_cfg["load_in_4bit"]

    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
        )
        print(f"Loaded model with Unsloth: {model_name}")

    except Exception as e:
        print(f"Unsloth failed ({e}), falling back to transformers + peft")
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        lora_config = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        print(f"Loaded model with transformers+peft: {model_name}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            f"Tokenizer for {model_name} has no chat_template. "
            "Instruction masking requires a chat template."
        )

    return model, tokenizer


class _CompletionOnlyCollator:
    """Data collator that masks instruction tokens in labels.

    Only tokens after the response template are trained on.
    All preceding tokens get label -100 (ignored by cross-entropy loss).
    """

    def __init__(self, tokenizer: Any, response_token_ids: list[int]) -> None:
        self.tokenizer = tokenizer
        self.response_token_ids = response_token_ids
        self.ignore_index = -100

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate features and mask instruction tokens."""
        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        resp_len = len(self.response_token_ids)

        for i in range(labels.shape[0]):
            ids = batch["input_ids"][i].tolist()
            # Find the last occurrence of response template
            response_start = -1
            for j in range(len(ids) - resp_len, -1, -1):
                if ids[j : j + resp_len] == self.response_token_ids:
                    response_start = j + resp_len
                    break

            if response_start > 0:
                labels[i, :response_start] = self.ignore_index
            # Also mask padding
            if self.tokenizer.pad_token_id is not None:
                labels[i, labels[i] == self.tokenizer.pad_token_id] = (
                    self.ignore_index
                )

        batch["labels"] = labels
        return batch


def _detect_response_template(tokenizer: Any) -> str:
    """Detect assistant turn start token from the tokenizer's chat_template.

    Renders a dummy conversation and finds the text immediately before
    the assistant's response content.

    Args:
        tokenizer: Tokenizer with chat_template.

    Returns:
        Response template string for instruction masking.

    Raises:
        ValueError: If assistant turn marker cannot be detected.
    """
    test_messages = [
        {"role": "user", "content": "TEST_INPUT"},
        {"role": "assistant", "content": "TEST_OUTPUT"},
    ]
    formatted = tokenizer.apply_chat_template(
        test_messages, tokenize=False, add_generation_prompt=False,
    )
    idx = formatted.find("TEST_OUTPUT")
    if idx == -1:
        raise ValueError(
            "Cannot detect response template: 'TEST_OUTPUT' not found "
            f"in formatted text: {formatted!r}"
        )
    # Walk backward from TEST_OUTPUT to find the assistant turn marker.
    # Template is the line containing the assistant turn start, e.g.:
    #   "<start_of_turn>model\n" -> we want "<start_of_turn>model"
    # Find the second-to-last newline before TEST_OUTPUT.
    before = formatted[:idx]
    # Strip trailing newline(s) between template and content
    before_stripped = before.rstrip("\n")
    line_start = before_stripped.rfind("\n") + 1
    template = before_stripped[line_start:]
    if not template.strip():
        raise ValueError(
            "Detected empty response template. "
            f"Formatted text: {formatted!r}"
        )
    return template


def train(
    config: dict[str, Any],
    config_path: str | Path,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full training pipeline.

    Args:
        config: Full training config dict.
        config_path: Path to the original config file (copied to experiment dir).
        resume_from: Path to existing experiment directory to resume from.
            If provided, skips new experiment ID creation and resumes
            from the latest checkpoint in that directory.

    Returns:
        Training result summary dict.
    """
    train_cfg = config["training"]
    data_cfg = config["data"]
    output_cfg = config["output"]

    set_seed(train_cfg["seed"])

    if resume_from is not None:
        exp_dir = Path(resume_from)
        if not exp_dir.exists():
            raise FileNotFoundError(f"Resume directory not found: {exp_dir}")
        match = re.match(r"exp_(\d+)", exp_dir.name)
        exp_id = int(match.group(1)) if match else 0
    else:
        exp_id = next_experiment_id(output_cfg["dir"])
        exp_dir = Path(output_cfg["dir"]) / f"exp_{exp_id:03d}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(config_path, exp_dir / "config.yaml")

    print(f"Experiment: exp_{exp_id:03d}")
    print(f"Output: {exp_dir}")

    model, tokenizer = load_model_and_tokenizer(config)

    max_seq_length = config["model"]["max_seq_length"]
    train_dataset = load_jsonl(data_cfg["train_path"], tokenizer, max_seq_length)
    eval_dataset = load_jsonl(data_cfg["eval_path"], tokenizer, max_seq_length)

    train_limit = data_cfg.get("train_limit")
    eval_limit = data_cfg.get("eval_limit")
    if train_limit and train_limit < len(train_dataset):
        train_dataset = train_dataset.select(range(train_limit))
    if eval_limit and eval_limit < len(eval_dataset):
        eval_dataset = eval_dataset.select(range(eval_limit))
    print(f"Data: train={len(train_dataset)}, eval={len(eval_dataset)}")

    # Detect assistant turn start token from chat_template for instruction masking.
    response_template = _detect_response_template(tokenizer)
    response_token_ids = tokenizer.encode(
        response_template, add_special_tokens=False,
    )
    print(f"Response template for masking: {response_template!r}")
    print(f"Response token IDs: {response_token_ids}")

    collator = _CompletionOnlyCollator(
        tokenizer=tokenizer,
        response_token_ids=response_token_ids,
    )

    early_stopping_patience = train_cfg.get("early_stopping_patience", 0)
    use_early_stopping = early_stopping_patience > 0

    training_args = SFTConfig(
        output_dir=str(exp_dir / "checkpoints"),
        max_length=max_seq_length,
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        eval_strategy=train_cfg["eval_strategy"],
        eval_steps=train_cfg.get("eval_steps"),
        save_strategy="epoch",
        logging_steps=10,
        seed=train_cfg["seed"],
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 0),
        dataloader_pin_memory=train_cfg.get("dataloader_pin_memory", False),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", False),
        load_best_model_at_end=use_early_stopping,
        metric_for_best_model="eval_loss" if use_early_stopping else None,
    )

    callbacks = []
    if use_early_stopping:
        from transformers import EarlyStoppingCallback

        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience,
            ),
        )
        print(f"Early stopping enabled (patience={early_stopping_patience})")

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        data_collator=collator,
        callbacks=callbacks,
    )

    # Resume from checkpoint if available
    checkpoint_dir = exp_dir / "checkpoints"
    last_checkpoint = None
    if checkpoint_dir.exists():
        checkpoints = sorted(checkpoint_dir.glob("checkpoint-*"))
        if checkpoints:
            last_checkpoint = str(checkpoints[-1])
            print(f"Resuming from checkpoint: {last_checkpoint}")

    print("Starting training...")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    adapter_dir = exp_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Adapter saved: {adapter_dir}")

    if output_cfg.get("save_merged", False):
        try:
            from unsloth import FastLanguageModel
            merged_dir = exp_dir / "merged"
            model.save_pretrained_merged(
                str(merged_dir), tokenizer,
            )
            print(f"Merged model saved: {merged_dir}")
        except Exception as e:
            print(f"Merged save skipped (Unsloth required): {e}")

    eval_entries = [
        x for x in trainer.state.log_history if "eval_loss" in x
    ]
    epoch_metrics = []
    for entry in eval_entries:
        epoch_metrics.append({
            "epoch": entry.get("epoch"),
            "eval_loss": entry.get("eval_loss"),
            "step": entry.get("step"),
        })

    best_checkpoint_epoch = None
    early_stopped_at_epoch = None
    if use_early_stopping and trainer.state.best_model_checkpoint:
        best_ckpt = trainer.state.best_model_checkpoint
        best_checkpoint_epoch = trainer.state.best_metric
        for em in epoch_metrics:
            if em["eval_loss"] == trainer.state.best_metric:
                best_checkpoint_epoch = em["epoch"]
                break
    actual_epochs = eval_entries[-1]["epoch"] if eval_entries else train_cfg["epochs"]
    if actual_epochs < train_cfg["epochs"]:
        early_stopped_at_epoch = actual_epochs

    log_data = {
        "experiment_id": f"exp_{exp_id:03d}",
        "model": config["model"]["name"],
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset),
        "epochs_configured": train_cfg["epochs"],
        "epochs_completed": actual_epochs,
        "early_stopped": early_stopped_at_epoch is not None,
        "early_stopped_at_epoch": early_stopped_at_epoch,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "train_loss": train_result.training_loss,
        "train_runtime_seconds": train_result.metrics.get(
            "train_runtime", 0
        ),
        "epoch_metrics": epoch_metrics,
    }

    log_data["eval_loss"] = (
        eval_entries[-1]["eval_loss"] if eval_entries else None
    )

    log_path = exp_dir / "training_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    print(f"Training log: {log_path}")

    return log_data


def main() -> None:
    """CLI entry point for training."""
    parser = argparse.ArgumentParser(
        description="Fine-tune strategy LLM with LoRA.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to existing experiment directory to resume training from",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    result = train(config, config_path=args.config, resume_from=args.resume_from)

    print("\n=== Training Complete ===")
    print(f"Experiment: {result['experiment_id']}")
    print(f"Train loss: {result['train_loss']:.4f}")
    if result.get("eval_loss") is not None:
        print(f"Eval loss: {result['eval_loss']:.4f}")


if __name__ == "__main__":
    main()
