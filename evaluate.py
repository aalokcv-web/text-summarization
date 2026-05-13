"""
Evaluation script — computes ROUGE scores on test samples
Author: Alok CV
"""

from summarizer import load_model, summarize, evaluate_rouge, reading_time_reduction
from datasets import load_dataset
import json


def run_evaluation(num_samples: int = 50, model_path: str = "facebook/bart-large-cnn"):
    """
    Run ROUGE evaluation on CNN/DailyMail test split.

    Args:
        num_samples: Number of test articles to evaluate.
        model_path: Path to fine-tuned model or HF model name.
    """
    print(f"Loading {num_samples} test samples from CNN/DailyMail...")
    dataset = load_dataset("cnn_dailymail", "3.0.0", split="test")
    samples = dataset.select(range(num_samples))

    tokenizer, model, device = load_model(model_path)

    rouge1_scores, rouge2_scores, rougeL_scores, reductions = [], [], [], []

    for i, sample in enumerate(samples):
        article = sample["article"]
        reference = sample["highlights"]

        generated = summarize(article, tokenizer, model, device)
        scores = evaluate_rouge(reference, generated)
        reduction = reading_time_reduction(article, generated)

        rouge1_scores.append(scores["ROUGE-1"])
        rouge2_scores.append(scores["ROUGE-2"])
        rougeL_scores.append(scores["ROUGE-L"])
        reductions.append(reduction)

        if (i + 1) % 10 == 0:
            print(f"Processed {i+1}/{num_samples} samples...")

    results = {
        "num_samples": num_samples,
        "avg_ROUGE-1": round(sum(rouge1_scores) / len(rouge1_scores), 4),
        "avg_ROUGE-2": round(sum(rouge2_scores) / len(rouge2_scores), 4),
        "avg_ROUGE-L": round(sum(rougeL_scores) / len(rougeL_scores), 4),
        "avg_reading_time_reduction_%": round(sum(reductions) / len(reductions), 1),
    }

    print("\n=== Evaluation Results ===")
    for k, v in results.items():
        print(f"  {k}: {v}")

    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to evaluation_results.json")

    return results


if __name__ == "__main__":
    run_evaluation(num_samples=50)
