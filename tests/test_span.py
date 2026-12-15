"""Offline CPU cases agreed by Sơn and Việt. No pretrained weights or data required."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from src.evaluation.span import (
    B, I, O, align, comment_f1, content_offsets, decode, evaluate_spans, group_targets, positions,
)
from src.train_span import best_epoch, update_window
from src.vihos import pool_logits


def groups(text, offsets, **kwargs):
    n = len(offsets)
    return align(text, content_offsets(text, offsets, [0] * n, [1] * n), **kwargs)


def gold(text, spans, key="a"):
    return {"text": text, "sample_id": key, "index_spans": sorted(positions(spans)), "char_spans": spans}


def pred(spans, key="a"):
    return {"sample_id": key, "predicted_char_spans": spans}


@pytest.mark.parametrize("actual,guess,expected", [
    ([], [], 1),
    ([], [2], 0),
    ([2, 3], [], 0),
    ([2, 3], [5, 6], 0),
    ([1, 2, 5, 6], [1, 2], 2/3),
    ([1, 2, 4, 5], [1, 2, 3, 4, 5], 8/9),
    ([1, 2, 4, 5], [1, 2, 4, 5], 1),
], ids=[f"F{i:02d}" for i in range(1, 8)])
def test_comment_f1(actual, guess, expected):
    assert comment_f1(actual, guess) == pytest.approx(expected, abs=1e-9)


def test_A01_duplicate_logits_one_loss_and_gradients():
    for repeats in (1, 2):
        gs = groups("A 😅", [(2, 3)] * (4 * repeats))
        logits = torch.tensor([[[0., 4., 0.], [0., 0., 2.], [0., 4., 0.], [2., 0., 0.]] * repeats],
                              requires_grad=True)
        pooled = pool_logits(logits, [gs])
        torch.testing.assert_close(pooled, torch.tensor([[0.5, 2., 0.5]]))
        assert pooled.argmax(1).tolist() == [B]
        loss = torch.nn.functional.cross_entropy(pooled, torch.tensor([B]), reduction="none")
        assert loss.numel() == 1
        loss.sum().backward()
        assert torch.isfinite(logits.grad).all() and (logits.grad.abs().sum(-1) > 0).all()
        torch.testing.assert_close(logits.grad, logits.grad[:, :1].expand_as(logits.grad))
    assert pool_logits(torch.zeros(1, 1, 3), [groups("x", [(0, 1)])]).argmax(1).item() == O


def test_A02_transitive_and_touching():
    stats = Counter()
    gs = groups("abcdef", [(3, 5), (1, 4), (0, 2), (5, 6)], stats=stats)
    assert [(g.start, g.end, g.members) for g in gs] == [(0, 5, (2, 1, 0)), (5, 6, (3,))]
    assert stats["partial_overlap_groups"] == 1


def test_A03_ignore_padding_special_empty_whitespace():
    parts = content_offsets(" x", [(0, 2), (0, 0), (0, 1), (0, 2), (1, 2)],
                            [1, 0, 0, 0, 0], [1, 1, 1, 1, 0])
    assert parts == [(1, 2, 3)]
    logits = torch.arange(15.).reshape(1, 5, 3)
    torch.testing.assert_close(pool_logits(logits, [align(" x", parts)]), logits[0, 3:4])
    assert pool_logits(logits, [[]]).shape == (0, 3)
    with pytest.raises(ValueError):
        groups("x", [(0, 2)])


def _window(sizes):
    # At weight zero the two types of example have CE exactly 1 and 3.
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    initial = schedule.last_epoch
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    batches = [[SimpleNamespace(groups=range(len(values)), labels=[O] * len(values), values=values)]
               for values in sizes]

    def forward(batch):
        values = torch.tensor(batch[0].values, dtype=torch.float32)
        x = torch.log(torch.expm1(values) / 2) + model.weight.reshape(())
        return torch.stack([torch.zeros_like(x), x, x], dim=1)

    loss = update_window(model, opt, schedule, scaler, batches, forward)
    return loss, model.weight.item(), schedule.last_epoch - initial, len(opt.state)


def test_A04_unequal_micro_batches():
    split = _window([[1], [3, 3, 3]])
    assert split[0] == pytest.approx(2.5)
    assert split == pytest.approx(_window([[1, 3, 3, 3]]))
    assert split[1] < 0 and split[2] == 1


def test_A05_empty_microbatch_and_empty_update():
    assert _window([[1], [], [3]]) == pytest.approx(_window([[1], [3]]))
    assert _window([[], []]) == (None, 0, 0, 0)


def test_U01_uncovered_accent():
    gs = groups("a\u0301", [(0, 1)])
    assert gs[0].end == 2
    assert decode("a\u0301", gs, [O]) == []


def test_U02_covered_accent():
    gs = groups("a\u0301", [(0, 1), (1, 2)])
    assert [(g.start, g.end) for g in gs] == [(0, 1), (1, 2)]


def test_U03_chained_accents():
    assert groups("a\u0323\u0301 x", [(0, 1)])[0].end == 3
    assert groups("!\u0301", [(0, 1)])[0].end == 1


def test_U04_truncated_mark_stays_uncovered():
    assert groups("a\u0301", [(0, 1)], full_coverage={0, 1})[0].end == 1


def test_G01_half_is_positive():
    gs = groups("abcd", [(0, 4)])
    assert [group_targets("abcd", gs, [[0, n]])[0] for n in (1, 2, 3)] == [O, B, B]
    assert group_targets("ab cd", groups("ab cd", [(0, 5)]), [[0, 2]]) == [B]


def test_G02_one_or_two_spans():
    gs = groups("ab cd", [(0, 2), (3, 5)])
    assert group_targets("ab cd", gs, [[0, 5]]) == [B, I]
    assert group_targets("ab cd", gs, [[0, 2], [3, 5]]) == [B, B]


def test_G03_tie_first_span():
    stats = Counter()
    gs = groups("abcdef", [(0, 5), (5, 6)])
    assert group_targets("abcdef", gs, [[0, 2], [3, 6]], stats) == [B, B]
    assert stats["gold_ties"] == stats["multi_gold_groups"] == 1


def test_G04_gap_inside_gold():
    text = "ab!cd"
    gs = groups(text, [(0, 2), (3, 5)])
    labels = group_targets(text, gs, [[0, 5]])
    assert labels == [B, I]
    assert comment_f1(range(5), positions(decode(text, gs, labels))) == pytest.approx(8/9)


def test_D01_space_and_boundaries():
    text = "Mày là đồ ngu"
    gs = groups(text, [(7, 9), (10, 13)])
    stats = Counter()
    assert decode(text, gs, [B, I], stats) == [[7, 13]]
    assert stats["joined_spaces"] == 1
    assert decode(text, gs, [B, B]) == [[7, 9], [10, 13]]


def test_D02_orphan_I_and_punctuation():
    stats = Counter()
    assert decode("ab!cd", groups("ab!cd", [(0, 2), (3, 5)]), [I, I], stats) == [[0, 2], [3, 5]]
    assert stats["bio_repairs"] == 2


def test_D03_touching_spans_retain_B():
    scores = evaluate_spans([gold("abcd", [[0, 4]])], [pred([[0, 2], [2, 4]])])
    assert scores["span_macro_f1"] == 1
    assert scores["accuracy"] == 3/4


def test_D04_truncated_gold_still_scored():
    from src.vihos import encode_example

    def tokenizer(text, truncation, **kwargs):
        n = kwargs["max_length"] if truncation else len(text)
        return {"input_ids": list(range(n)), "attention_mask": [1] * n,
                "special_tokens_mask": [0] * n, "offset_mapping": [(i, i+1) for i in range(n)]}

    row = gold("a" * 132, [[130, 132]])
    stats = Counter()
    ex = encode_example(tokenizer, row, 128, True, stats)
    assert stats["truncated_comments"] == 1 and stats["gold_lost_to_truncation"] == 2
    scores = evaluate_spans([row], [pred(decode(row["text"], ex.groups, ex.labels))])
    assert scores["span_macro_f1"] == scores["span_f1_positive"] == 0
    assert scores["positive_count"] == 1


def test_V01_match_by_id_and_aggregate():
    rows = [gold("Mày là đồ ngu", [[7, 13]]), gold("Mày là đồ ngu", [], "b")]
    predictions = [pred([[10, 13]]), pred([], "b")]
    scores = evaluate_spans(rows, predictions)
    assert scores == evaluate_spans(rows, predictions[::-1])
    assert scores["span_macro_f1"] == pytest.approx(5/6)
    assert scores["span_f1_positive"] == pytest.approx(2/3)
    for wrong, key in [(predictions[:1], "b"), (predictions + [pred([], "extra-id")], "extra-id"),
                       (predictions * 2, "'a'"), ([pred([], "")], "''")]:
        with pytest.raises(ValueError, match=key):
            evaluate_spans(rows, wrong)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_spans(rows * 2, predictions)


def test_V02_invalid_boundaries():
    for spans in ([[-1, 1]], [[2, 2]], [[0, 4]], [[True, 2]], [[0, 2], [1, 3]], [[2, 3], [0, 1]]):
        with pytest.raises(ValueError, match="dev a"):
            evaluate_spans([gold("abc", [])], [pred(spans)])
    assert evaluate_spans([gold("abc", [])], [pred([])])["accuracy"] == 1


def test_V03_clean_and_empty_splits():
    scores = evaluate_spans([gold("abc", [])], [pred([])])
    assert scores["span_macro_f1"] == 1 and scores["positive_count"] == 0
    assert scores["span_f1_positive"] is None
    assert scores["macro_f1"] == pytest.approx(1/3)
    with pytest.raises(ValueError, match="empty"):
        evaluate_spans([], [])


def test_V04_prediction_independent_of_gold():
    text = "ab cd"
    gs = groups(text, [(0, 2), (3, 5)])
    logits = torch.tensor([[[0., 1., 0.], [0., 0., 1.]]])
    results = []
    for spans in ([[0, 5]], []):
        row = gold(text, spans)
        group_targets(text, gs, spans)
        guess = decode(text, gs, pool_logits(logits, [gs]).argmax(1).tolist())
        assert guess == [[0, 5]]
        results.append(evaluate_spans([row], [pred(guess)])["span_macro_f1"])
    assert results == [1, 0]


def test_V05_full_precision_then_earliest():
    history = [{"epoch": i, "span_macro_f1": score}
               for i, score in enumerate((0.80101, 0.80104, 0.80104), 1)]
    assert best_epoch(history)["epoch"] == 2
