"""Check the original three CSVs and the shared ViCTSD JSONL files."""
import csv
import hashlib
import json
from pathlib import Path

from src.data.hashing import compute_dataset_fingerprint, compute_split_fingerprint
from src.data.text_normalization import normalize_text_light

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "529c4655c7c2694400123086bac09128676ac9cb7cd2ebe2e19cc6583d8aa34a"
SOURCES = {
    "train": ("train", 7000, 759, "a3e73479120738fb7965b01e23d5737c25c2cde909d7c3b5a6faf52d13a3b3f2"),
    "dev": ("valid", 2000, 232, "e3950ee6a16375d566f58d3fc1206dab76fc8e41e340bb580ca0ae2e5ea61f83"),
    "test": ("test", 1000, 110, "e341013ca7441a5f2621b9347bd933f4d920d080b9931136ee8827d0ac0b2672"),
}


def verify_victsd():
    manifest = json.loads((ROOT / "data/manifests/uit-victsd.json").read_text("utf-8"))
    assert manifest["label2id"] == {"NON_TOXIC": 0, "TOXIC": 1}
    ids, hashes = set(), {}
    for split, (name, count, toxic, sha) in SOURCES.items():
        raw = ROOT / f"data/raw/uit-victsd/ViCTSD_{name}.csv"
        info = manifest["splits"][split]
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == sha, raw
        with raw.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        with (ROOT / info["path"]).open(encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
        assert len(rows) == len(items) == count == info["num_samples"]
        assert info["dropped_count"] == 0
        for i, (row, item) in enumerate(zip(rows, items)):
            assert row[""] not in ids, row[""]
            ids.add(row[""])
            assert item == dict(sample_id=f"uit-victsd_{split}_{i:06d}",
                                text=normalize_text_light(row["Comment"]),
                                label={"0": "NON_TOXIC", "1": "TOXIC"}[row["Toxicity"]]), (split, i)
        assert sum(x["label"] == "TOXIC" for x in items) == toxic
        hashes[split] = compute_split_fingerprint(items)
        assert hashes[split] == info["fingerprint"]
    assert len(ids) == 10000
    assert compute_dataset_fingerprint(hashes) == manifest["dataset_fingerprint"] == EXPECTED


def test_victsd():
    if not (ROOT / "data/raw/uit-victsd").exists() and not (ROOT / "data/processed/uit-victsd").exists():
        from unittest import SkipTest
        raise SkipTest("Build uit-victsd locally first")
    verify_victsd()


if __name__ == "__main__":
    verify_victsd()
    print("OK: 10000 records, original IDs, labels, split order and fingerprints")

