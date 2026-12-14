"""Evaluate a predictions CSV containing `prediction` and `reference` columns."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from src.evaluation.metrics import HUMAN_REVIEW_COLUMNS, automatic_metrics

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--bertscore", action="store_true")
    args = parser.parse_args()
    df = pd.read_csv(args.predictions)
    if not {"prediction", "reference"}.issubset(df.columns):
        raise ValueError("CSV must contain prediction and reference columns")
    metrics = automatic_metrics(df.prediction.fillna(""), df.reference.fillna(""), bertscore=args.bertscore)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    review = df.reindex(columns=[c for c in HUMAN_REVIEW_COLUMNS if c in df.columns]).copy()
    for column in HUMAN_REVIEW_COLUMNS:
        if column not in review: review[column] = ""
    review[HUMAN_REVIEW_COLUMNS].to_csv(args.output.with_name("human_review.csv"), index=False)
    print(json.dumps(metrics, indent=2))
if __name__ == "__main__": main()
