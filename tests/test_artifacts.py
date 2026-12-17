"""No downloads or models. Every example and checkpoint here is synthetic."""
import csv
import os
import random
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import run_benchmark as bench
from scripts.summarize_results import summarize
from scripts.verify_results import FILES, verify
from src import evaluate, train, vihos
from src.artifacts import PAIRS, ROOT, check_sources, index, seal, sha, verify_lock
from src.data.hashing import compute_split_fingerprint
from src.data.io_utils import load_yaml, read_json, read_jsonl, write_json, write_jsonl


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for module, key in [(train, "REPO_ROOT"), (evaluate, "ROOT"), (vihos, "ROOT")]:
        monkeypatch.setattr(module, key, tmp_path)
    for ds, mod in PAIRS:
        cfg = load_yaml(ROOT / f"configs/experiments/{mod}/{ds}.yaml")
        write_json(tmp_path / f"configs/experiments/{mod}/{ds}.yaml", cfg)
        dataset = load_yaml(ROOT / cfg["dataset_config"])
        span = ds == "vihos"
        labels = dataset["bio_label2id" if span else "label2id"]
        metric = dataset["primary_metric"]
        run = tmp_path / "outputs" / ds / mod / "seed_42"
        cfg.update(seed=42, primary_metric=metric, label2id=labels, task_type=dataset["task_type"],
                   optimizer="adamw_fused" if span else "adamw_torch_fused", split_fingerprints={})
        splits = {}
        for split in ("train", "dev", "test"):
            gold, pred = [], []
            for i in range(6):
                key = f"fake-{ds}-{split}-{i}"
                item = dict(sample_id=key, text=f"abc {i}")
                guess = dict(sample_id=key)
                if span:
                    item.update(index_spans=[0] if i % 2 else [], char_spans=[[0, 1]] if i % 2 else [])
                    guess["predicted_char_spans"] = [[0, 1]] if i in (1, 2, 3) else []
                else:
                    item["label"] = list(labels)[i % len(labels)]
                    guess["predicted_label"] = list(labels)[(i + int(i == 0)) % len(labels)]
                gold.append(item)
                pred.append(guess)
            path = cfg[split + "_file"]
            write_jsonl(tmp_path / path, gold)
            fp = compute_split_fingerprint(gold, "index_spans" if span else "label")
            cfg["split_fingerprints"][split] = fp
            splits[split] = dict(path=path, fingerprint=fp)
            if split != "train":
                write_jsonl(run / ("predictions_dev.jsonl" if split == "dev" else "predictions.jsonl"), pred)
        write_json(tmp_path / f"data/manifests/{ds}.json", dict(label2id=labels, splits=splits))
        write_json(run / "resolved_config.json", cfg)
        for split, suffix in [("dev", "_dev"), ("test", "")]:
            score = evaluate.evaluate(run, split, run / f"predictions{suffix}.jsonl")
            write_json(run / f"metrics{suffix}.json", score)
            if split == "dev":
                history = [{"epoch": i, "step": i * 3, metric: score[metric]} for i in range(1, 11)]
                write_json(run / "selection.json", dict(criterion=metric, epochs=history,
                           selected_epoch=1, selected_step=3, **{"selected_" + metric: score[metric]}))
    return tmp_path


def test_simulated_72(lab):
    checks = []
    for ds, mod in PAIRS:
        run = lab / "outputs" / ds / mod / "seed_42"
        for split, suffix in [("dev", "_dev"), ("test", "")]:
            pred = read_jsonl(run / f"predictions{suffix}.jsonl")
            shuffled = pred.copy()
            random.Random(42).shuffle(shuffled)
            for name, items in zip(("ORIGINAL", "REVERSED", "SHUFFLED_42"), (pred, pred[::-1], shuffled)):
                path = lab / "scratch.jsonl"
                write_jsonl(path, items)
                got = evaluate.evaluate(run, split, path)
                assert got == read_json(run / f"metrics{suffix}.json")
                if ds == "vihos":
                    assert got["span_macro_f1"] == pytest.approx(4/6)
                    assert got["span_f1_positive"] == pytest.approx(2/3)
                else:
                    assert got["accuracy"] == pytest.approx(5/6)
                checks.append((ds, mod, split, name, "PASS"))
    assert len(set(checks)) == 72
    if os.getenv("SIMULATION_LOG"):
        with Path(os.environ["SIMULATION_LOG"]).open("x", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("dataset", "model", "split", "order", "synthetic"))
            writer.writerows(checks)


def test_bad_inputs(lab):
    run = lab / "outputs/uit-victsd/visobert/seed_42"
    pred = read_jsonl(run / "predictions.jsonl")
    cfg = read_json(run / "resolved_config.json")
    for bad in (pred[:-1], pred + pred[:1], pred + [dict(pred[0], sample_id="extra")],
                [dict(pred[0], predicted_label="bad")] + pred[1:], read_jsonl(run / "predictions_dev.jsonl")):
        with pytest.raises(ValueError):
            evaluate.rescore(cfg, "test", bad)
    cfg["test_file"] = cfg["dev_file"]
    with pytest.raises(ValueError):
        evaluate.rescore(cfg, "test", pred)


def test_lock(tmp_path):
    run = tmp_path
    metric = "macro_f1"
    write_json(run / "resolved_config.json", dict(dataset="uit-vihsd", model="bamibert",
               seed=42, primary_metric=metric))
    history = [dict(epoch=i, step=i, macro_f1=0.7) for i in range(1, 11)]
    write_json(run / "selection.json", dict(criterion=metric, epochs=history, selected_epoch=1,
               selected_step=1, selected_macro_f1=0.7))
    write_json(run / "metrics_dev.json", dict(macro_f1=0.7))
    write_jsonl(run / "predictions_dev.jsonl", [{"sample_id": "mock"}])
    checkpoint = run / "checkpoint"
    checkpoint.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json",
                 "special_tokens_map.json", "model.safetensors"):
        (checkpoint / name).write_bytes(b"mock")
    seal(run)
    verify_lock(run)
    with pytest.raises(FileExistsError):
        seal(run)
    (checkpoint / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Lock mismatch"):
        verify_lock(run)


def test_dry_run(lab, monkeypatch):
    call = Mock()
    monkeypatch.setattr(bench.subprocess, "run", call)
    jobs = list(bench.plan(lab))
    assert len(jobs) == 12 and all(state == "CONFLICT" and not bad for state, bad, _ in jobs)
    assert len(list(bench.plan(lab, "vihos", "visobert"))) == 1
    bench.dispatch(jobs, False, False)
    with pytest.raises(ValueError):
        bench.dispatch(jobs, True, True)
    call.assert_not_called()


def test_archive(lab):
    runs, out = lab / "outputs", lab / "tables"
    entries = []
    for ds, mod in PAIRS:
        run = runs / ds / mod / "seed_42"
        for split, suffix in [("dev", "_dev"), ("test", "")]:
            entries.append(dict(dataset=ds, model=mod, seed=42, split=split, gold_fingerprint="a"*64,
                           zip_sha256="b"*64, metrics_sha256=sha(run / f"metrics{suffix}.json"),
                           prediction_sha256=sha(run / f"predictions{suffix}.jsonl"),
                           selection_sha256=sha(run / "selection.json"), config_sha256=sha(run / "resolved_config.json")))
    path = lab / "sources.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    sources = check_sources(path, sha(path))
    summarize(runs, out, sources)
    assert len(index(out / "summary.csv", ["test"])) == len(index(out / "dev.csv", ["dev"])) == 12
    with pytest.raises(FileExistsError):
        summarize(runs, out, sources)
    (out / "sources.csv").write_bytes(path.read_bytes())
    for name in FILES:
        if not (out / name).exists():
            (out / name).parent.mkdir(exist_ok=True)
            (out / name).write_bytes(b"fixture")
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha(out/name)}  {name}\n" for name in FILES))
    verify(out, sha(path))
    (out / "summary.csv").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(out, sha(path))
    (runs / "uit-vihsd/bamibert/seed_42/metrics.json").write_bytes(b"old")
    with pytest.raises(ValueError, match="Wrong source"):
        summarize(runs, lab / "reject", sources)
    assert not (lab / "reject").exists()

def test_execution_stops_on_error(monkeypatch):
    import subprocess
    calls = Mock(side_effect=[None, subprocess.CalledProcessError(1, "mock")])
    monkeypatch.setattr(bench.subprocess, "run", calls)
    jobs = [("COMPLETE", [], [["skip"]]), ("NEW", [], [["train"], ["dev"], ["lock"], ["test"]])]
    bench.dispatch(jobs, False, True)
    calls.assert_not_called()
    with pytest.raises(ValueError):
        bench.dispatch(jobs, True, False)
    with pytest.raises(subprocess.CalledProcessError):
        bench.dispatch(jobs, True, True)
    assert [c.args[0][-1] for c in calls.call_args_list] == ["train", "dev"]


def test_reject_wrong_checkpoint_history(lab):
    run = lab / "outputs/uit-victsd/bamibert/seed_42"
    with pytest.raises(ValueError, match="after test"):
        seal(run)
    from src.artifacts import check_selection
    sel = read_json(run / "selection.json")
    sel.update(selected_epoch=2, selected_step=6)
    write_json(run / "selection.json", sel)
    with pytest.raises(ValueError, match="best epoch"):
        check_selection(run)


def test_missing_or_duplicate_sources(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("dataset,model,seed,split\nvihos,bamibert,42,dev\nvihos,bamibert,42,dev\n")
    with pytest.raises(ValueError, match="Wrong keys"):
        check_sources(path, sha(path))
    with pytest.raises(ValueError, match="Untrusted"):
        check_sources(path, "0"*64)
