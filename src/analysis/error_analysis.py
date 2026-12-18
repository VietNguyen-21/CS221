import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.io_utils import load_yaml, read_json, read_jsonl, write_json, write_jsonl
from src.evaluation.classification import evaluate_classification


def _resolve_repo_path(repo_root: Path, path_value: str | Path) -> Path:
    """Resolve a path relative to repo_root unless it is already absolute."""
    path_obj = Path(path_value)
    return path_obj if path_obj.is_absolute() else (repo_root / path_obj)


def _read_prediction_map(pred_path: Path, valid_labels: set[str]) -> dict[str, str]:
    """Read sample_id to predicted_label mapping and reject duplicates or unknown labels."""
    predictions = read_jsonl(pred_path)
    mapping: dict[str, str] = {}
    for idx, row in enumerate(predictions):
        if "sample_id" not in row or "predicted_label" not in row:
            raise ValueError(f"Row {idx} in {pred_path} missing sample_id or predicted_label")
        sample_id = str(row["sample_id"])
        pred_label = str(row["predicted_label"])
        if sample_id in mapping:
            raise ValueError(f"Duplicate sample_id {sample_id!r} in {pred_path}")
        if pred_label not in valid_labels:
            raise ValueError(f"Unknown predicted_label {pred_label!r} for {sample_id} in {pred_path}")
        mapping[sample_id] = pred_label
    return mapping


def load_aligned_predictions(
    gold_path: Path,
    pred_paths: Mapping[str, Path],
    label2id: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Align gold records with one or two prediction files strictly by sample_id."""
    valid_labels = set(label2id.keys())
    gold_records = read_jsonl(gold_path)
    if not gold_records:
        raise ValueError(f"Gold file {gold_path} is empty")
    seen_gold_ids: set[str] = set()
    for idx, rec in enumerate(gold_records):
        sample_id = str(rec["sample_id"])
        gold_label = str(rec["label"])
        if sample_id in seen_gold_ids:
            raise ValueError(f"Duplicate gold sample_id {sample_id!r} at row {idx}")
        if gold_label not in valid_labels:
            raise ValueError(f"Unknown gold label {gold_label!r} for {sample_id}")
        seen_gold_ids.add(sample_id)
    pred_maps: dict[str, dict[str, str]] = {}
    for model_name, pred_path in pred_paths.items():
        mapping = _read_prediction_map(pred_path, valid_labels)
        missing = seen_gold_ids - mapping.keys()
        extra = mapping.keys() - seen_gold_ids
        if missing or extra:
            raise ValueError(
                f"Mismatched sample_id set for {model_name}: missing={len(missing)}, extra={len(extra)}"
            )
        pred_maps[model_name] = mapping
    aligned: list[dict[str, Any]] = []
    for rec in gold_records:
        sample_id = str(rec["sample_id"])
        entry: dict[str, Any] = {
            "sample_id": sample_id,
            "text": str(rec["text"]),
            "gold_label": str(rec["label"]),
        }
        for model_name, mapping in pred_maps.items():
            entry[f"{model_name}_pred"] = mapping[sample_id]
        aligned.append(entry)
    return aligned


def verify_against_saved_metrics(
    computed: Mapping[str, Any],
    metrics_path: Path,
    abs_tol: float = 1e-9,
) -> bool:
    """Verify recomputed metrics and confusion matrix match saved metrics.json when present."""
    if not metrics_path.is_file():
        return False
    saved = read_json(metrics_path)
    for key in ("accuracy", "macro_f1", "weighted_f1"):
        if abs(float(computed[key]) - float(saved[key])) > abs_tol:
            raise ValueError(f"Metric {key} mismatch vs {metrics_path}: {computed[key]} != {saved[key]}")
    if computed["confusion_matrix"] != saved["confusion_matrix"]:
        raise ValueError(f"Confusion matrix mismatch vs {metrics_path}")
    return True


def build_per_class_rows(
    dataset_name: str,
    metrics_by_model: Mapping[str, Mapping[str, Any]],
    model_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Build per-class precision, recall, F1, support, and optional delta_f1 rows."""
    rows: list[dict[str, Any]] = []
    baseline_f1_by_label: dict[str, float] = {}
    if len(model_order) == 2:
        second_model = model_order[1]
        for item in metrics_by_model[second_model]["per_class"]:
            baseline_f1_by_label[str(item["label"])] = float(item["f1"])
    for model_name in model_order:
        model_metrics = metrics_by_model[model_name]
        for item in model_metrics["per_class"]:
            label_name = str(item["label"])
            f1_val = float(item["f1"])
            row: dict[str, Any] = {
                "dataset": dataset_name,
                "model": model_name,
                "label": label_name,
                "precision": round(float(item["precision"]), 6),
                "recall": round(float(item["recall"]), 6),
                "f1": round(f1_val, 6),
                "support": int(item["support"]),
            }
            if len(model_order) == 2:
                delta = f1_val - baseline_f1_by_label[label_name] if model_name == model_order[0] else 0.0
                row["delta_f1_vs_second"] = round(delta, 6)
            rows.append(row)
    return rows


def summarize_confusion_pairs(
    aligned_records: Sequence[Mapping[str, Any]],
    pred_key: str,
) -> list[dict[str, Any]]:
    """Count misclassified gold-to-predicted label pairs sorted by descending frequency."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    total_errors = 0
    for rec in aligned_records:
        gold_label = str(rec["gold_label"])
        pred_label = str(rec[pred_key])
        if pred_label != gold_label:
            pair_counts[(gold_label, pred_label)] += 1
            total_errors += 1
    results: list[dict[str, Any]] = []
    for (gold_label, pred_label), count in pair_counts.most_common():
        results.append(
            {
                "gold_label": gold_label,
                "predicted_label": pred_label,
                "count": int(count),
                "share_of_errors": round(count / total_errors, 6) if total_errors else 0.0,
            }
        )
    return results


def extract_single_model_error_cases(
    aligned_records: Sequence[Mapping[str, Any]],
    model_name: str,
) -> list[dict[str, Any]]:
    """Extract misclassified samples for one model with an empty reason field for review."""
    pred_key = f"{model_name}_pred"
    cases: list[dict[str, Any]] = []
    for rec in aligned_records:
        gold_label = str(rec["gold_label"])
        pred_label = str(rec[pred_key])
        if pred_label != gold_label:
            cases.append(
                {
                    "sample_id": str(rec["sample_id"]),
                    "gold_label": gold_label,
                    "predicted_label": pred_label,
                    "error_pair": f"{gold_label} -> {pred_label}",
                    "text": str(rec["text"]),
                    "reason": "",
                }
            )
    return cases


def extract_dual_model_cases(
    aligned_records: Sequence[Mapping[str, Any]],
    model_a: str,
    model_b: str,
) -> tuple[dict[str, int], dict[str, list[dict[str, Any]]]]:
    """Categorize aligned predictions of two models into agreement and error buckets."""
    key_a = f"{model_a}_pred"
    key_b = f"{model_b}_pred"
    counts: dict[str, int] = {
        "both_correct": 0,
        f"only_{model_a}_correct": 0,
        f"only_{model_b}_correct": 0,
        "both_wrong_same_pred": 0,
        "both_wrong_diff_pred": 0,
    }
    buckets: dict[str, list[dict[str, Any]]] = {
        f"only_{model_a}_correct": [],
        f"only_{model_b}_correct": [],
        "both_wrong_same_pred": [],
        "both_wrong_diff_pred": [],
    }
    for rec in aligned_records:
        gold_label = str(rec["gold_label"])
        pred_a = str(rec[key_a])
        pred_b = str(rec[key_b])
        correct_a = pred_a == gold_label
        correct_b = pred_b == gold_label
        if correct_a and correct_b:
            counts["both_correct"] += 1
            continue
        if correct_a and not correct_b:
            category = f"only_{model_a}_correct"
        elif correct_b and not correct_a:
            category = f"only_{model_b}_correct"
        elif pred_a == pred_b:
            category = "both_wrong_same_pred"
        else:
            category = "both_wrong_diff_pred"
        counts[category] += 1
        buckets[category].append(
            {
                "sample_id": str(rec["sample_id"]),
                "category": category,
                "gold_label": gold_label,
                key_a: pred_a,
                key_b: pred_b,
                "text": str(rec["text"]),
                "reason": "",
            }
        )
    return counts, buckets


def plot_confusion_matrices(
    metrics_by_model: Mapping[str, Mapping[str, Any]],
    model_order: Sequence[str],
    dataset_name: str,
    output_path: Path,
    dpi: int = 300,
    split: str = "test",
) -> Path:
    """Plot row-normalized and raw confusion matrices at high DPI for one or two models."""
    num_models = len(model_order)
    first_labels = [str(lbl) for lbl in metrics_by_model[model_order[0]]["labels"]]
    num_classes = len(first_labels)
    panel_size = max(4.8, 0.72 * num_classes + 2.2)
    fig, axes = plt.subplots(1, num_models, figsize=(panel_size * num_models + 0.6, panel_size))
    if num_models == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes)
    tick_font = 8.5 if num_classes >= 6 else 9.5
    cell_font = 7.5 if num_classes >= 6 else 9.0
    for ax, model_name in zip(axes_list, model_order):
        m = metrics_by_model[model_name]
        labels = [str(lbl) for lbl in m["labels"]]
        cm = m["confusion_matrix"]
        row_pcts: list[list[float]] = []
        for row in cm:
            row_sum = sum(row)
            row_pcts.append([(val / row_sum * 100.0) if row_sum else 0.0 for val in row])
        ax.imshow(row_pcts, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        ticks = list(range(len(labels)))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=tick_font)
        ax.set_yticklabels(labels, fontsize=tick_font)
        ax.set_xlabel("Predicted label", fontsize=10)
        ax.set_ylabel("True label", fontsize=10)
        acc_pct = float(m["accuracy"]) * 100.0
        wf1_pct = float(m["weighted_f1"]) * 100.0
        mf1_pct = float(m["macro_f1"]) * 100.0
        ax.set_title(
            f"{model_name.upper()}\nAcc {acc_pct:.2f}% | WF1 {wf1_pct:.2f}% | MF1 {mf1_pct:.2f}%",
            fontsize=10.5,
            pad=10,
        )
        for i, row in enumerate(cm):
            for j, val in enumerate(row):
                pct = row_pcts[i][j]
                text_color = "white" if pct >= 55.0 else "black"
                ax.text(
                    j,
                    i,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=cell_font,
                )
    fig.suptitle(f"{dataset_name} — Confusion Matrix ({split.title()} Split)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_per_class_f1(
    metrics_by_model: Mapping[str, Mapping[str, Any]],
    model_order: Sequence[str],
    dataset_name: str,
    output_path: Path,
    dpi: int = 300,
    split: str = "test",
) -> Path:
    """Plot per-class F1 percentage bars with class support labels for one or two models."""
    first_model = metrics_by_model[model_order[0]]
    per_class_first = first_model["per_class"]
    labels = [str(item["label"]) for item in per_class_first]
    supports = [int(item["support"]) for item in per_class_first]
    num_classes = len(labels)
    fig_width = max(6.8, 1.15 * num_classes + 1.8)
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    x_positions = list(range(num_classes))
    num_models = len(model_order)
    bar_width = 0.56 if num_models == 1 else 0.36
    palette = ["#2563EB", "#D97706"]
    for idx, model_name in enumerate(model_order):
        per_class = metrics_by_model[model_name]["per_class"]
        scores_pct = [float(item["f1"]) * 100.0 for item in per_class]
        offset = 0.0 if num_models == 1 else (idx - 0.5) * bar_width
        bars = ax.bar(
            [pos + offset for pos in x_positions],
            scores_pct,
            width=bar_width,
            label=model_name.upper(),
            color=palette[idx % len(palette)],
        )
        for bar, val in zip(bars, scores_pct):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [f"{lbl}\n(n={sup})" for lbl, sup in zip(labels, supports)],
        rotation=20 if num_classes >= 6 else 0,
        ha="right" if num_classes >= 6 else "center",
        fontsize=9,
    )
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("F1-score (%)", fontsize=10)
    ax.set_title(f"{dataset_name} — Per-Class F1 & Support ({split.title()} Split)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if num_models > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_csv_rows(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    """Write rows to a UTF-8 CSV file with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_combined_per_class_csv(
    csv_paths: Sequence[Path],
    output_path: Path,
) -> Path:
    """Merge multiple per-class CSV summary files into one consolidated table."""
    all_rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    for path in csv_paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and not fieldnames:
                fieldnames = list(reader.fieldnames)
            for row in reader:
                all_rows.append(dict(row))
    if not fieldnames:
        raise ValueError("No CSV rows or headers found to aggregate")
    write_csv_rows(output_path, all_rows, fieldnames)
    return output_path


def analyze_runs(
    dataset_name: str,
    dataset_config_path: Path,
    split: str,
    run_dirs: Mapping[str, Path],
    figures_dir: Path,
    summary_dir: Path,
    cases_output_dir: Path,
    dpi: int = 300,
) -> dict[str, Any]:
    """Run full per-class metrics, confusion plotting, and error-case extraction for one or two runs."""
    if not 1 <= len(run_dirs) <= 2:
        raise ValueError(f"Expected 1 or 2 runs, got {len(run_dirs)}")
    ds_cfg = load_yaml(dataset_config_path)
    label2id = {str(k): int(v) for k, v in ds_cfg["label2id"].items()}
    ordered_labels = [str(lbl) for lbl in sorted(label2id, key=label2id.__getitem__)]
    repo_root = dataset_config_path.resolve().parents[2]
    gold_path = _resolve_repo_path(repo_root, ds_cfg["processed_dir"]) / f"{split}.jsonl"
    pred_suffix = "_dev" if split == "dev" else ""
    model_order = list(run_dirs.keys())
    pred_paths = {m: run_dirs[m] / f"predictions{pred_suffix}.jsonl" for m in model_order}
    aligned = load_aligned_predictions(gold_path, pred_paths, label2id)
    y_true = [rec["gold_label"] for rec in aligned]
    metrics_by_model: dict[str, Any] = {}
    verified_against_saved: dict[str, bool] = {}
    confusion_pairs_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_name in model_order:
        y_pred = [rec[f"{model_name}_pred"] for rec in aligned]
        computed = evaluate_classification(y_true, y_pred, ordered_labels)
        metrics_path = run_dirs[model_name] / f"metrics{pred_suffix}.json"
        verified_against_saved[model_name] = verify_against_saved_metrics(computed, metrics_path)
        metrics_by_model[model_name] = computed
        confusion_pairs_by_model[model_name] = summarize_confusion_pairs(aligned, f"{model_name}_pred")
    tag = "_vs_".join(model_order) + ("_dev" if split == "dev" else "")
    cm_fig = plot_confusion_matrices(
        metrics_by_model=metrics_by_model,
        model_order=model_order,
        dataset_name=dataset_name,
        output_path=figures_dir / f"{dataset_name}_{tag}_confusion_matrix.png",
        dpi=dpi,
        split=split,
    )
    f1_fig = plot_per_class_f1(
        metrics_by_model=metrics_by_model,
        model_order=model_order,
        dataset_name=dataset_name,
        output_path=figures_dir / f"{dataset_name}_{tag}_per_class_f1.png",
        dpi=dpi,
        split=split,
    )
    per_class_rows = build_per_class_rows(dataset_name, metrics_by_model, model_order)
    per_class_csv = summary_dir / f"{dataset_name}_{tag}_per_class.csv"
    csv_fields = ["dataset", "model", "label", "precision", "recall", "f1", "support"]
    if len(model_order) == 2:
        csv_fields.append("delta_f1_vs_second")
    write_csv_rows(per_class_csv, per_class_rows, csv_fields)
    cases_csv_path = cases_output_dir / f"{tag}_error_cases.csv"
    cases_jsonl_path = cases_output_dir / f"{tag}_error_cases.jsonl"
    summary_payload: dict[str, Any] = {
        "dataset": dataset_name,
        "split": split,
        "models": model_order,
        "num_samples": len(aligned),
        "verified_against_saved_metrics": verified_against_saved,
        "overall_metrics": {
            m: {
                "accuracy": round(float(metrics_by_model[m]["accuracy"]), 6),
                "weighted_f1": round(float(metrics_by_model[m]["weighted_f1"]), 6),
                "macro_f1": round(float(metrics_by_model[m]["macro_f1"]), 6),
            }
            for m in model_order
        },
        "per_class": per_class_rows,
        "top_confusion_pairs": {m: confusion_pairs_by_model[m][:10] for m in model_order},
        "figures": {
            "confusion_matrix": str(cm_fig),
            "per_class_f1": str(f1_fig),
        },
        "per_class_csv": str(per_class_csv),
    }
    if len(model_order) == 1:
        model_name = model_order[0]
        cases = extract_single_model_error_cases(aligned, model_name)
        write_jsonl(cases_jsonl_path, cases)
        write_csv_rows(
            cases_csv_path,
            cases,
            ["sample_id", "gold_label", "predicted_label", "error_pair", "text", "reason"],
        )
        summary_payload["num_error_cases"] = len(cases)
    else:
        model_a, model_b = model_order
        bucket_counts, buckets = extract_dual_model_cases(aligned, model_a, model_b)
        all_cases = [case for bucket in buckets.values() for case in bucket]
        write_jsonl(cases_jsonl_path, all_cases)
        write_csv_rows(
            cases_csv_path,
            all_cases,
            ["sample_id", "category", "gold_label", f"{model_a}_pred", f"{model_b}_pred", "text", "reason"],
        )
        summary_payload["comparison_breakdown"] = bucket_counts
        summary_payload["num_error_or_disagreement_cases"] = len(all_cases)
    summary_json_path = summary_dir / f"{dataset_name}_{tag}_summary.json"
    # Preserve usable runtime paths for callers, but publish portable paths only.
    def portable(path: Path) -> str:
        resolved = path.resolve()
        if resolved.is_relative_to(repo_root):
            return resolved.relative_to(repo_root).as_posix()
        return path.name

    published = dict(summary_payload)
    published["figures"] = {k: portable(Path(v)) for k, v in summary_payload["figures"].items()}
    published["per_class_csv"] = portable(per_class_csv)
    write_json(summary_json_path, published)
    summary_payload["summary_json"] = str(summary_json_path)
    summary_payload["cases_csv"] = str(cases_csv_path)
    summary_payload["cases_jsonl"] = str(cases_jsonl_path)
    return summary_payload


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for error analysis execution."""
    parser = argparse.ArgumentParser(description="Analyze classification errors for one or two model runs.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--dataset-config", type=Path, default=None)
    parser.add_argument("--split", default="test", choices=("dev", "test"))
    parser.add_argument("--run-a", required=True, type=Path)
    parser.add_argument("--model-a", default=None)
    parser.add_argument("--run-b", type=Path, default=None)
    parser.add_argument("--model-b", default=None)
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/error_analysis/figures"))
    parser.add_argument("--summary-dir", type=Path, default=Path("outputs/error_analysis/tables"))
    parser.add_argument("--cases-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def _infer_model_name(run_dir: Path, fallback: str) -> str:
    """Infer model name from resolved_config.json or fallback label."""
    cfg_path = run_dir / "resolved_config.json"
    if cfg_path.is_file():
        return str(read_json(cfg_path).get("model", fallback))
    return fallback


def main() -> None:
    """Execute single- or dual-model error analysis from command-line arguments."""
    args = parse_args()
    repo_root = args.repo_root.resolve()
    ds_cfg = (
        _resolve_repo_path(repo_root, args.dataset_config)
        if args.dataset_config is not None
        else repo_root / "configs" / "datasets" / f"{args.dataset}.yaml"
    )
    run_a = _resolve_repo_path(repo_root, args.run_a)
    model_a = args.model_a or _infer_model_name(run_a, "model_a")
    run_dirs: dict[str, Path] = {model_a: run_a}
    if args.run_b is not None:
        run_b = _resolve_repo_path(repo_root, args.run_b)
        model_b = args.model_b or _infer_model_name(run_b, "model_b")
        run_dirs[model_b] = run_b
    cases_dir = (
        _resolve_repo_path(repo_root, args.cases_dir)
        if args.cases_dir is not None
        else repo_root / "outputs" / args.dataset / "error_analysis"
    )
    result = analyze_runs(
        dataset_name=args.dataset,
        dataset_config_path=ds_cfg,
        split=args.split,
        run_dirs=run_dirs,
        figures_dir=_resolve_repo_path(repo_root, args.figures_dir),
        summary_dir=_resolve_repo_path(repo_root, args.summary_dir),
        cases_output_dir=cases_dir,
        dpi=args.dpi,
    )
    print(f"Analyzed {result['dataset']} ({result['split']}) models={result['models']} n={result['num_samples']}")
    for model_name, scores in result["overall_metrics"].items():
        print(
            f"  {model_name}: acc={scores['accuracy']*100:.2f}% "
            f"wf1={scores['weighted_f1']*100:.2f}% mf1={scores['macro_f1']*100:.2f}%"
        )
    print(f"  saved figures: {result['figures']}")


if __name__ == "__main__":
    main()
