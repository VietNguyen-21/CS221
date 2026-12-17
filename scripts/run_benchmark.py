"""Plan by default. Execute only on explicit request in a clean working copy."""
import argparse
import subprocess
import sys

from src.artifacts import DATASETS, MODELS, LOCK, PAIRS, ROOT, require, verify_lock
from src.data.io_utils import load_yaml, read_json, read_jsonl
from src.data.hashing import compute_split_fingerprint


def status(run):
    if not run.exists():
        return "NEW"
    if (run / LOCK).is_file() and all((run / name).is_file() for name in ("metrics.json", "predictions.jsonl")):
        verify_lock(run)
        cfg = read_json(run / "resolved_config.json")
        require((cfg["dataset"], cfg["model"]) == (run.parent.parent.name, run.parent.name),
                "Wrong run location")
        metric = cfg["primary_metric"]
        require(0 <= read_json(run / "metrics.json")[metric] <= 1
                and read_jsonl(run / "predictions.jsonl"), "Invalid completed run")
        return "COMPLETE"
    return "CONFLICT"


def plan(root, dataset=None, model=None):
    for ds, mod in PAIRS:
        if (dataset and dataset != ds) or (model and model != mod):
            continue
        cfg = f"configs/experiments/{mod}/{ds}.yaml"
        rel = f"outputs/{ds}/{mod}/seed_42"
        conf = load_yaml(root / cfg)
        require((conf["dataset"], conf["model"], conf.get("seed", 42)) == (ds, mod, 42), cfg)
        require(conf["fp16"] is True and conf["epochs"] == 10 and conf["max_length"] == 128
                and conf["micro_batch_size"] * conf["gradient_accumulation_steps"] == 40,
                f"Invalid training parameters: {cfg}")
        issue = []
        manifest = read_json(root / f"data/manifests/{ds}.json")
        for split in ("train", "dev", "test"):
            path = root / conf[f"{split}_file"]
            meta = manifest["splits"][split]
            if not path.is_file() or path != root / meta["path"]:
                issue.append(split)
            elif compute_split_fingerprint(read_jsonl(path), "index_spans" if ds == "vihos" else "label") != meta["fingerprint"]:
                issue.append(split)
        ev = ["-m", "src.evaluate", "--run-dir", rel]
        yield status(root / rel), issue, [
            ["-m", "src.train", "--config", cfg, "--seed", "42"],
            ev + ["--split", "dev"], ev + ["--lock-dev"], ev + ["--split", "test"],
        ]


def dispatch(jobs, execute, gpu):
    for state, issues, commands in jobs:
        print(state, "bad/missing splits:", issues)
        for command in commands:
            print("python", *command)
    print("CUDA single device:", gpu, "execute:", execute)
    if not execute:
        return
    require(gpu and all(not errors and state != "CONFLICT" for state, errors, _ in jobs),
            "Preflight failed. Preserve incomplete runs and use a clean copy.")
    for state, _, commands in jobs:
        if state == "NEW":
            for command in commands:
                subprocess.run([sys.executable, *command], cwd=ROOT, check=True)


if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=MODELS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    dispatch(list(plan(ROOT, args.dataset, args.model)), args.execute,
             torch.cuda.is_available() and torch.cuda.device_count() == 1)
