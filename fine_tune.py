"""
Fine-tuning script for Abstractive Text Summarisation
Uses Hugging Face Trainer API on CNN/DailyMail dataset
Author: Alok CV
"""

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
from datasets import load_dataset
from rouge_score import rouge_scorer
import numpy as np


# ── Config ──────────────────────────────────────────────────────────────
MODEL_NAME = "facebook/bart-large-cnn"
DATASET_NAME = "cnn_dailymail"
DATASET_VERSION = "3.0.0"
OUTPUT_DIR = "./fine_tuned_model"

MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 150
BATCH_SIZE = 4
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01


# ── Load tokenizer & model ───────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


# ── Dataset ──────────────────────────────────────────────────────────────
def load_data(sample_size: int = 5000):
    """Load a subset of CNN/DailyMail for faster training."""
    dataset = load_dataset(DATASET_NAME, DATASET_VERSION)
    train = dataset["train"].select(range(sample_size))
    val = dataset["validation"].select(range(500))
    return train, val


def preprocess(examples):
    """Tokenize inputs and targets."""
    inputs = tokenizer(
        examples["article"],
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding="max_length",
    )
    targets = tokenizer(
        examples["highlights"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding="max_length",
    )
    inputs["labels"] = targets["input_ids"]
    return inputs


# ── ROUGE metric ─────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    scorer_obj = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    r1, r2, rl = [], [], []
    for pred, label in zip(decoded_preds, decoded_labels):
        scores = scorer_obj.score(label, pred)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)

    return {
        "rouge1": round(np.mean(r1), 4),
        "rouge2": round(np.mean(r2), 4),
        "rougeL": round(np.mean(rl), 4),
    }


# ── Training ─────────────────────────────────────────────────────────────
def fine_tune():
    train_dataset, val_dataset = load_data()

    tokenized_train = train_dataset.map(preprocess, batched=True, remove_columns=train_dataset.column_names)
    tokenized_val = val_dataset.map(preprocess, batched=True, remove_columns=val_dataset.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        predict_with_generate=True,
        fp16=True,                      # Set False if no GPU
        logging_dir="./logs",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="rouge1",
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting fine-tuning...")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    fine_tune()
