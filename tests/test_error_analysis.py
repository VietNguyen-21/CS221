import csv
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.analysis.error_analysis import analyze_runs, load_aligned_predictions
from src.data.io_utils import read_json, write_json, write_jsonl

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_DIR: Path = REPO_ROOT / "configs" / "datasets"
FIGURES_DIR: Path = REPO_ROOT / "results" / "figures"
SUMMARY_DIR: Path = REPO_ROOT / "results" / "error_analysis"


def test_load_aligned_predictions_rejects_mismatched_ids(tmp_path: Path) -> None:
    """Verify sample_id alignment raises ValueError on missing, extra, duplicate, or invalid labels."""
    label2id = {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}
    gold_path = tmp_path / "gold.jsonl"
    write_jsonl(
        gold_path,
        [
            {"sample_id": "id_0", "text": "a", "label": "CLEAN"},
            {"sample_id": "id_1", "text": "b", "label": "HATE"},
        ],
    )
    missing_pred = tmp_path / "missing.jsonl"
    write_jsonl(missing_pred, [{"sample_id": "id_0", "predicted_label": "CLEAN"}])
    with pytest.raises(ValueError):
        load_aligned_predictions(gold_path, {"visobert": missing_pred}, label2id)
    dup_pred = tmp_path / "dup.jsonl"
    write_jsonl(
        dup_pred,
        [
            {"sample_id": "id_0", "predicted_label": "CLEAN"},
            {"sample_id": "id_0", "predicted_label": "HATE"},
        ],
    )
    with pytest.raises(ValueError):
        load_aligned_predictions(gold_path, {"visobert": dup_pred}, label2id)
    bad_label_pred = tmp_path / "bad_lbl.jsonl"
    write_jsonl(
        bad_label_pred,
        [
            {"sample_id": "id_0", "predicted_label": "CLEAN"},
            {"sample_id": "id_1", "predicted_label": "UNKNOWN"},
        ],
    )
    with pytest.raises(ValueError):
        load_aligned_predictions(gold_path, {"visobert": bad_label_pred}, label2id)


def _reference(dataset: str, model: str) -> dict[str, float]:
    # A clean checkout has the frozen benchmark, not local training outputs.
    with (REPO_ROOT / "results" / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        row, = (r for r in csv.DictReader(f) if r["dataset"] == dataset and r["model"] == model
                and r["seed"] == "42" and r["split"] == "test")
    return {k: float(row[k]) for k in ("accuracy", "macro_f1", "weighted_f1")}


def test_single_model_analysis_matches_saved_visobert_runs() -> None:
    """Verify generated summaries and PNG figures match saved ViSoBERT metrics across all three datasets."""
    assert (SUMMARY_DIR / "visobert_3datasets_per_class.csv").is_file()
    for dataset_name in ("uit-vsmec", "vispamreviews", "sa-vlsp2016"):
        summary_json = SUMMARY_DIR / f"{dataset_name}_visobert_summary.json"
        per_class_csv = SUMMARY_DIR / f"{dataset_name}_visobert_per_class.csv"
        cm_png = FIGURES_DIR / f"{dataset_name}_visobert_confusion_matrix.png"
        f1_png = FIGURES_DIR / f"{dataset_name}_visobert_per_class_f1.png"
        assert summary_json.is_file()
        assert per_class_csv.is_file()
        assert cm_png.is_file() and cm_png.read_bytes().startswith(b"\x89PNG")
        assert f1_png.is_file() and f1_png.read_bytes().startswith(b"\x89PNG")
        summary = read_json(summary_json)
        assert summary["verified_against_saved_metrics"]["visobert"] is True
        saved_metrics = _reference(dataset_name, "visobert")
        overall = summary["overall_metrics"]["visobert"]
        assert overall["accuracy"] == pytest.approx(saved_metrics["accuracy"], abs=1e-5)
        assert overall["macro_f1"] == pytest.approx(saved_metrics["macro_f1"], abs=1e-5)
        assert overall["weighted_f1"] == pytest.approx(saved_metrics["weighted_f1"], abs=1e-5)


def test_dual_model_comparison_mode_end_to_end(tmp_path: Path) -> None:
    """Verify dual-model comparison categorizes disagreement buckets, generates plots, and writes cases."""
    proc_dir = tmp_path / "data" / "processed" / "uit-vihsd"
    cfg_dir = tmp_path / "configs" / "datasets"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ds_cfg_path = cfg_dir / "uit-vihsd.yaml"
    ds_cfg: dict[str, Any] = {
        "dataset_name": "uit-vihsd",
        "processed_dir": str(proc_dir),
        "label2id": {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2},
    }
    with ds_cfg_path.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(ds_cfg, handle, sort_keys=False)
    gold_rows = [
        {"sample_id": "h_0", "text": "câu bình thường", "label": "CLEAN"},
        {"sample_id": "h_1", "text": "vl thật sự", "label": "OFFENSIVE"},
        {"sample_id": "h_2", "text": "câu chuẩn mực", "label": "CLEAN"},
        {"sample_id": "h_3", "text": "đồ rác rưởi", "label": "HATE"},
        {"sample_id": "h_4", "text": "khó hiểu quá", "label": "HATE"},
    ]
    write_jsonl(proc_dir / "test.jsonl", gold_rows)
    run_a = tmp_path / "outputs" / "uit-vihsd" / "visobert" / "seed_42"
    run_b = tmp_path / "outputs" / "uit-vihsd" / "bamibert" / "seed_42"
    write_jsonl(
        run_a / "predictions.jsonl",
        [
            {"sample_id": "h_0", "predicted_label": "CLEAN"},
            {"sample_id": "h_1", "predicted_label": "OFFENSIVE"},
            {"sample_id": "h_2", "predicted_label": "OFFENSIVE"},
            {"sample_id": "h_3", "predicted_label": "CLEAN"},
            {"sample_id": "h_4", "predicted_label": "OFFENSIVE"},
        ],
    )
    write_jsonl(
        run_b / "predictions.jsonl",
        [
            {"sample_id": "h_0", "predicted_label": "CLEAN"},
            {"sample_id": "h_1", "predicted_label": "CLEAN"},
            {"sample_id": "h_2", "predicted_label": "CLEAN"},
            {"sample_id": "h_3", "predicted_label": "CLEAN"},
            {"sample_id": "h_4", "predicted_label": "CLEAN"},
        ],
    )
    write_json(
        run_a / "metrics.json",
        {
            "accuracy": 0.4,
            "macro_f1": 1.0 / 3.0,
            "weighted_f1": 0.3,
            "labels": ["CLEAN", "OFFENSIVE", "HATE"],
            "confusion_matrix": [[1, 1, 0], [0, 1, 0], [1, 1, 0]],
        },
    )
    fig_dir = tmp_path / "results" / "figures"
    sum_dir = tmp_path / "results" / "error_analysis"
    cases_dir = tmp_path / "outputs" / "uit-vihsd" / "error_analysis"
    result = analyze_runs(
        dataset_name="uit-vihsd",
        dataset_config_path=ds_cfg_path,
        split="test",
        run_dirs={"visobert": run_a, "bamibert": run_b},
        figures_dir=fig_dir,
        summary_dir=sum_dir,
        cases_output_dir=cases_dir,
        dpi=150,
    )
    assert result["verified_against_saved_metrics"] == {"visobert": True, "bamibert": False}
    assert result["comparison_breakdown"] == {
        "both_correct": 1,
        "only_visobert_correct": 1,
        "only_bamibert_correct": 1,
        "both_wrong_same_pred": 1,
        "both_wrong_diff_pred": 1,
    }
    assert result["num_error_or_disagreement_cases"] == 4
    cm_path = Path(result["figures"]["confusion_matrix"])
    f1_path = Path(result["figures"]["per_class_f1"])
    assert cm_path.is_file() and cm_path.read_bytes().startswith(b"\x89PNG")
    assert f1_path.is_file() and f1_path.read_bytes().startswith(b"\x89PNG")
    assert Path(result["cases_csv"]).is_file()
    assert Path(result["cases_jsonl"]).is_file()

    published = read_json(Path(result["summary_json"]))
    assert published["figures"]["confusion_matrix"] == cm_path.relative_to(tmp_path).as_posix()
    assert published["per_class_csv"].startswith("results/error_analysis/")
    write_jsonl(proc_dir / "dev.jsonl", gold_rows)
    for run in (run_a, run_b):
        (run / "predictions_dev.jsonl").write_bytes((run / "predictions.jsonl").read_bytes())
    dev = analyze_runs(
        "uit-vihsd", ds_cfg_path, "dev", {"visobert": run_a, "bamibert": run_b},
        fig_dir, sum_dir, cases_dir, dpi=60,
    )
    for k in ("summary_json", "per_class_csv", "cases_csv", "cases_jsonl"):
        assert dev[k] != result[k] and Path(dev[k]).is_file()
    assert set(dev["figures"].values()).isdisjoint(result["figures"].values())
    assert read_json(Path(result["summary_json"])) == published


def test_dual_model_all_five_datasets_verified_and_figures_valid() -> None:
    """Verify dual-model summaries and figures exist and match saved metrics across 5 sets."""
    assert (SUMMARY_DIR / "all_5_classification_visobert_vs_bamibert_per_class.csv").is_file()
    for dataset_name in ("uit-vihsd", "uit-vsmec", "vispamreviews", "sa-vlsp2016", "uit-victsd"):
        summary_json = SUMMARY_DIR / f"{dataset_name}_visobert_vs_bamibert_summary.json"
        per_class_csv = SUMMARY_DIR / f"{dataset_name}_visobert_vs_bamibert_per_class.csv"
        cm_png = FIGURES_DIR / f"{dataset_name}_visobert_vs_bamibert_confusion_matrix.png"
        f1_png = FIGURES_DIR / f"{dataset_name}_visobert_vs_bamibert_per_class_f1.png"
        assert summary_json.is_file()
        assert per_class_csv.is_file()
        assert cm_png.is_file() and cm_png.read_bytes().startswith(b"\x89PNG")
        assert f1_png.is_file() and f1_png.read_bytes().startswith(b"\x89PNG")
        summary = read_json(summary_json)
        assert summary["verified_against_saved_metrics"] == {"visobert": True, "bamibert": True}
        for model in ("visobert", "bamibert"):
            assert summary["overall_metrics"][model] == pytest.approx(
                _reference(dataset_name, model), abs=5.1e-7, rel=0
            )
        for path in [*summary["figures"].values(), summary["per_class_csv"]]:
            assert path.startswith("results/") and (REPO_ROOT / path).is_file()
