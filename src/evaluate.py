"""Reload a checkpoint or rescore a saved ViHOS predictions file."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

from src.data.io_utils import read_json, write_json, write_jsonl
from src.evaluation.classification import evaluate_classification
from src.train import load_split, tokenize_records


def align_labels(records, predictions):
    gold_by_id = {}
    for record in records:
        sample_id = record["sample_id"]
        if sample_id in gold_by_id:
            raise ValueError(f"Duplicate gold sample_id: {sample_id}")
        gold_by_id[sample_id] = record["label"]

    predicted_by_id = {}
    for prediction in predictions:
        sample_id = prediction["sample_id"]
        if sample_id in predicted_by_id:
            raise ValueError(f"Duplicate predicted sample_id: {sample_id}")
        predicted_by_id[sample_id] = prediction["predicted_label"]

    missing = gold_by_id.keys() - predicted_by_id.keys()
    extra = predicted_by_id.keys() - gold_by_id.keys()
    if missing or extra:
        raise ValueError(f"Mismatched sample_id sets: missing={sorted(missing)}, extra={sorted(extra)}")
    return list(gold_by_id.values()), [predicted_by_id[sample_id] for sample_id in gold_by_id]


def evaluate(run_dir: Path, split: str, predictions_file: Path | None = None):
    config = read_json(run_dir / "resolved_config.json")
    if config.get("task_type") == "span_extraction":
        from src.vihos import evaluate_run

        return evaluate_run(run_dir, config, split, predictions_file)
    if predictions_file is not None:
        raise ValueError("--predictions is supported for ViHOS only")
    split_file = config.get(f"{split}_file")
    if not split_file:
        raise ValueError(f"No {split} file configured for {run_dir}")
    label2id = config["label2id"]
    labels = sorted(label2id, key=label2id.__getitem__)
    records = load_split(split_file, label2id)
    if config["fp16"] and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to evaluate the checkpoint in fp16")

    checkpoint = run_dir / "checkpoint"
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if model.config.label2id != label2id:
        raise ValueError("Checkpoint label mapping differs from resolved_config.json")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(run_dir),
            per_device_eval_batch_size=config["micro_batch_size"],
            fp16=config["fp16"],
            seed=config["seed"],
            report_to="none",
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    encoded = tokenize_records(records, tokenizer, label2id, config["max_length"])
    result = trainer.predict(encoded)
    predicted_ids = result.predictions.argmax(axis=-1).tolist()
    predictions = [
        {"sample_id": record["sample_id"], "predicted_label": labels[label_id]}
        for record, label_id in zip(records, predicted_ids, strict=True)
    ]
    y_true, y_pred = align_labels(records, predictions)
    metrics = evaluate_classification(y_true, y_pred, labels)
    suffix = "_dev" if split == "dev" else ""
    write_jsonl(run_dir / f"predictions{suffix}.jsonl", predictions)
    write_json(run_dir / f"metrics{suffix}.json", metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--predictions", type=Path, help="Rescore ViHOS JSONL without loading a model or writing files")
    args = parser.parse_args()
    metrics = evaluate(args.run_dir, args.split, args.predictions)
    if "span_macro_f1" in metrics:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    else:
        print(f"{args.split} Macro-F1: {metrics['macro_f1']:.8f}")


if __name__ == "__main__":
    main()
