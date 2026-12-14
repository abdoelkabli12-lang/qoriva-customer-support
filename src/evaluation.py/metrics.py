"""Automatic text metrics plus a CSV-ready human-review rubric."""
from __future__ import annotations
from typing import Sequence

def automatic_metrics(predictions: Sequence[str], references: Sequence[str], *, bertscore: bool = False) -> dict[str, float]:
    if len(predictions) != len(references) or not predictions:
        raise ValueError("predictions and references must be non-empty sequences of equal length")
    import evaluate
    rouge = evaluate.load("rouge").compute(predictions=list(predictions), references=list(references))
    bleu = evaluate.load("sacrebleu").compute(predictions=list(predictions), references=[[r] for r in references])
    result = {"bleu": float(bleu["score"]), **{f"rouge_{k}": float(v) for k, v in rouge.items()}}
    if bertscore:
        score = evaluate.load("bertscore").compute(predictions=list(predictions), references=list(references), lang="en")
        result["bertscore_f1"] = sum(score["f1"]) / len(score["f1"])
    return result

HUMAN_REVIEW_COLUMNS = ["prompt", "reference", "prediction", "relevance_1_to_5", "accuracy_1_to_5", "coherence_1_to_5", "hallucination_yes_no", "reviewer_notes"]
