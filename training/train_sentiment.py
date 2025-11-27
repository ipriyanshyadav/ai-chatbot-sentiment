import os
from dataclasses import dataclass
from typing import Dict
import platform

import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import torch

MODEL_NAME = "distilbert-base-uncased"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models", "imdb-sentiment-model")
MAX_LENGTH = 256
BATCH_SIZE = 16
NUM_EPOCHS = 1


@dataclass
class SentimentConfig:
    model_name: str = MODEL_NAME
    output_dir: str = OUTPUT_DIR
    max_length: int = MAX_LENGTH
    batch_size: int = BATCH_SIZE
    num_epochs: int = NUM_EPOCHS


config = SentimentConfig()


def get_device():
    os_name = platform.system().lower()
    print(f"[Device] OS detected: {os_name}")


    if os_name == "darwin":
        if torch.backends.mps.is_available():
            print("[Device] Using Apple MPS (Metal GPU)")
            return torch.device("mps")
        else:
            print("[Device] MPS not available → using CPU")
            return torch.device("cpu")


    if torch.cuda.is_available():
        print("[Device] Using CUDA GPU")
        return torch.device("cuda")


    print("[Device] No GPU available → using CPU")
    return torch.device("cpu")


def load_and_prepare_data(tokenizer):
    dataset = load_dataset("imdb")

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=config.max_length,
        )

    tokenized_train = dataset["train"].map(tokenize_fn, batched=True)
    tokenized_test = dataset["test"].map(tokenize_fn, batched=True)


    tokenized_train = tokenized_train.rename_column("label", "labels")
    tokenized_test = tokenized_test.rename_column("label", "labels")


    tokenized_train.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )
    tokenized_test.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )


    val_ratio = 0.1
    val_size = int(len(tokenized_train) * val_ratio)
    split = tokenized_train.train_test_split(test_size=val_size)

    train_dataset = split["train"]
    val_dataset = split["test"]
    test_dataset = tokenized_test

    return train_dataset, val_dataset, test_dataset


def main():
    print(f"Output directory: {config.output_dir}")
    print(f"Absolute path: {os.path.abspath(config.output_dir)}")
    os.makedirs(config.output_dir, exist_ok=True)
    

    if os.path.exists(config.output_dir):
        print(f"✓ Directory created: {config.output_dir}")
    else:
        print(f"✗ Failed to create directory: {config.output_dir}")
        return


    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=2,
    )


    model.config.id2label = {0: "negative", 1: "positive"}
    model.config.label2id = {"negative": 0, "positive": 1}


    device = get_device()
    print(f"[Device] Using device for training: {device}")
    model.to(device)


    print("Loading and preparing data...")
    train_dataset, val_dataset, test_dataset = load_and_prepare_data(tokenizer)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")


    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def compute_metrics(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy.compute(predictions=preds, references=labels)["accuracy"]
        f1_macro = f1.compute(predictions=preds, references=labels, average="macro")[
            "f1"
        ]
        return {"accuracy": acc, "f1_macro": f1_macro}


    training_args = TrainingArguments(
        output_dir=config.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.num_epochs,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
    )


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )


    print("Starting training...")
    trainer.train()
    print("Training finished.")


    print("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    print("Test results:", test_results)


    print(f"Saving model to {config.output_dir} ...")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    expected_files = ["config.json", "tokenizer.json", "vocab.txt"]
    model_files = ["model.safetensors", "pytorch_model.bin"]
    model_found = False
    for model_file in model_files:
        if os.path.exists(os.path.join(config.output_dir, model_file)):
            expected_files.append(model_file)
            model_found = True
            break
    
    if not model_found:
        print("✗ No model file found (neither model.safetensors nor pytorch_model.bin)")
    
    for file in expected_files:
        file_path = os.path.join(config.output_dir, file)
        if os.path.exists(file_path):
            print(f"✓ {file} saved successfully")
        else:
            print(f"✗ {file} not found")
    
    print("Model saved.")


if __name__ == "__main__":
    main()
