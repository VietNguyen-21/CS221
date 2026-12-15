import pytest
from transformers import AutoTokenizer

from src.evaluate import align_labels


GOLD = [
    {"sample_id": "a", "label": "Anger"},
    {"sample_id": "b", "label": "Fear"},
]
PREDICTIONS = [
    {"sample_id": "b", "predicted_label": "Sadness"},
    {"sample_id": "a", "predicted_label": "Anger"},
]


def test_align_labels_uses_sample_id():
    assert align_labels(GOLD, PREDICTIONS) == (["Anger", "Fear"], ["Anger", "Sadness"])


@pytest.mark.parametrize(("predictions", "message"), [
    (PREDICTIONS[:1], r"missing=\['a'\]"),
    ([*PREDICTIONS, {"sample_id": "c", "predicted_label": "Fear"}], r"extra=\['c'\]"),
    ([*PREDICTIONS, PREDICTIONS[0]], "Duplicate predicted sample_id"),
])
def test_align_labels_rejects_invalid_prediction_ids(predictions, message):
    with pytest.raises(ValueError, match=message):
        align_labels(GOLD, predictions)


def test_align_labels_rejects_duplicate_gold_ids():
    with pytest.raises(ValueError, match="Duplicate gold sample_id"):
        align_labels([*GOLD, GOLD[0]], PREDICTIONS)


def test_visobert_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        "uitnlp/visobert", revision="80164d176be1df83c1c6ded102ae222efa10d6fb",
    )
    assert tokenizer("Cảm ơn anh 😎 nha cc")["input_ids"] == [0, 960, 450, 162, 3311, 87, 2285, 2]
