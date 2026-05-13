"""
Abstractive Text Summarisation using Hugging Face Transformers
Author: Alok CV
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rouge_score import rouge_scorer
import torch


MODEL_NAME = "facebook/bart-large-cnn"  # Pre-trained seq2seq model


def load_model(model_name: str = MODEL_NAME):
    """Load tokenizer and model."""
    print(f"Loading model: {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded on {device}")
    return tokenizer, model, device


def summarize(
    text: str,
    tokenizer,
    model,
    device: str,
    max_input_length: int = 1024,
    max_summary_length: int = 150,
    min_summary_length: int = 40,
    num_beams: int = 4,
) -> str:
    """
    Generate an abstractive summary for the given text.

    Args:
        text: Input article/document text.
        tokenizer: HuggingFace tokenizer.
        model: HuggingFace seq2seq model.
        device: 'cuda' or 'cpu'.
        max_input_length: Max tokens for input truncation.
        max_summary_length: Max tokens for generated summary.
        min_summary_length: Min tokens for generated summary.
        num_beams: Beam search width.

    Returns:
        Generated summary string.
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True,
        padding="longest",
    ).to(device)

    summary_ids = model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=max_summary_length,
        min_length=min_summary_length,
        num_beams=num_beams,
        length_penalty=2.0,
        early_stopping=True,
        no_repeat_ngram_size=3,
    )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary


def evaluate_rouge(reference: str, hypothesis: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.

    Args:
        reference: Ground-truth summary.
        hypothesis: Model-generated summary.

    Returns:
        Dict with ROUGE scores.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return {
        "ROUGE-1": round(scores["rouge1"].fmeasure, 4),
        "ROUGE-2": round(scores["rouge2"].fmeasure, 4),
        "ROUGE-L": round(scores["rougeL"].fmeasure, 4),
    }


def reading_time_reduction(original: str, summary: str) -> float:
    """Estimate % reduction in reading time (word count proxy)."""
    orig_words = len(original.split())
    summ_words = len(summary.split())
    if orig_words == 0:
        return 0.0
    reduction = (1 - summ_words / orig_words) * 100
    return round(reduction, 1)


if __name__ == "__main__":
    # --- Demo ---
    sample_text = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to
    the natural intelligence displayed by animals including humans. AI research has been
    defined as the field of study of intelligent agents, which refers to any system that
    perceives its environment and takes actions that maximize its chance of achieving its
    goals. The term "artificial intelligence" had previously been used to describe machines
    that mimic and display "human" cognitive skills associated with the human mind, such as
    learning and problem-solving. This definition has since been rejected by major AI
    researchers who now describe AI in terms of rationality and acting rationally, which
    does not limit how intelligence can be articulated. AI applications include advanced
    web search engines, recommendation systems, understanding human speech, self-driving
    cars, generative or creative tools, automated decision-making, and competing at the
    highest level in strategic game systems. As machines become increasingly capable,
    tasks considered to require intelligence are often removed from the definition of AI,
    a phenomenon known as the AI effect. For instance, optical character recognition is
    frequently excluded from things considered to be AI, having become a routine technology.
    """

    tokenizer, model, device = load_model()
    summary = summarize(sample_text, tokenizer, model, device)

    print("\n--- Original Text ---")
    print(sample_text.strip())
    print("\n--- Generated Summary ---")
    print(summary)

    reduction = reading_time_reduction(sample_text, summary)
    print(f"\nReading time reduced by approximately {reduction}%")
