"""ViHOS alignment and scoring in unmodified Python character coordinates."""

from collections import Counter
from dataclasses import dataclass
from unicodedata import combining

from src.data.schema import validate_span_records
from src.evaluation.classification import evaluate_classification


BIO = ("O", "B-T", "I-T")
O, B, I = range(3)


@dataclass(frozen=True)
class Group:
    start: int
    end: int
    members: tuple[int, ...]


def positions(spans):
    return {i for start, end in spans for i in range(start, end)}


def content_offsets(text, offsets, special, attention):
    """Return trimmed intervals with their original logit row indices."""
    parts = []
    for i, ((start, end), skip, enabled) in enumerate(zip(offsets, special, attention, strict=True)):
        if not 0 <= start <= end <= len(text):
            raise ValueError(f"Invalid token offset {i}: {(start, end)}")
        if skip or not enabled:
            continue
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            parts.append((start, end, i))
    return sorted(parts)


def coverage(parts):
    return {i for start, end, _ in parts for i in range(start, end)}


def align(text, parts, full_coverage=None, stats=None):
    """Merge intersecting intervals. A mark with its own truncated token stays lost."""
    covered = coverage(parts) if full_coverage is None else full_coverage
    groups = []
    k = 0
    while k < len(parts):
        start, end, index = parts[k]
        members = [index]
        first_end = end
        partial = False
        k += 1
        while k < len(parts) and parts[k][0] < end:
            left, right, index = parts[k]
            partial |= (left, right) != (start, first_end)
            end = max(end, right)
            members.append(index)
            k += 1
        if stats is not None and partial:
            stats["partial_overlap_groups"] += 1
        while (end < len(text) and end not in covered and combining(text[end])
               and (text[end - 1].isalpha() or combining(text[end - 1]))):
            end += 1
        groups.append(Group(start, end, tuple(members)))
    return groups


def group_targets(text, groups, gold_spans, stats=None):
    """Use gold only to construct supervision. Ties go to the earliest span."""
    owners = {i: start for start, end in gold_spans for i in range(start, end)}
    labels = []
    previous = None
    partial = 0
    for group in groups:
        content = [i for i in range(group.start, group.end) if not text[i].isspace()]
        votes = Counter(owners[i] for i in content if i in owners)
        hits = sum(votes.values())
        partial += 0 < hits < len(content)
        if not content or 2 * hits < len(content):
            labels.append(O)
            previous = None
            continue
        # Counter preserves the first occurrence in increasing character order.
        winner, best = votes.most_common(1)[0]
        if stats is not None and len(votes) > 1:
            stats["multi_gold_groups"] += 1
            if sum(v == best for v in votes.values()) > 1:
                stats["gold_ties"] += 1
        labels.append(I if previous == winner else B)
        previous = winner
    if stats is not None:
        stats["partial_gold_groups"] += partial
        stats["partial_gold_comments"] += int(partial > 0)
    return labels


def decode(text, groups, labels, stats=None):
    """Decode predictions without consulting gold, including adjacent B boundaries."""
    spans = []
    active = False
    for group, tag in zip(groups, labels, strict=True):
        if tag == O:
            active = False
            continue
        if tag not in (B, I):
            raise ValueError(f"Invalid BIO label: {tag}")
        if tag == I and active:
            gap = text[spans[-1][1]:group.start]
            if not gap or gap.isspace():
                spans[-1][1] = group.end
                if stats is not None:
                    stats["joined_spaces"] += len(gap)
                continue
        if tag == I and stats is not None:
            stats["bio_repairs"] += 1
        spans.append([group.start, group.end])
        active = True
    return spans


def comment_f1(gold_positions, predicted_positions):
    gold, pred = set(gold_positions), set(predicted_positions)
    if not gold and not pred:
        return 1.0
    return 2 * len(gold & pred) / (len(gold) + len(pred))


def character_labels(length, spans):
    labels = [BIO[O]] * length
    for start, end in spans:
        labels[start] = BIO[B]
        labels[start + 1:end] = [BIO[I]] * (end - start - 1)
    return labels


def _validate_intervals(spans, length, split, sample_id):
    previous = 0
    if not isinstance(spans, list):
        raise ValueError(f"{split} {sample_id}: expected a span list, got {spans!r}")
    for pair in spans:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(i) is not int for i in pair)
                or not previous <= pair[0] < pair[1] <= length):
            raise ValueError(f"{split} {sample_id}: invalid or overlapping span {pair!r}")
        previous = pair[1]


def validate_gold(records, split):
    if not records:
        raise ValueError(f"{split}: empty split")
    for row in records:
        if not isinstance(row, dict):
            raise ValueError(f"{split}: invalid record {row!r}")
        if isinstance(row.get("text"), str):
            _validate_intervals(row.get("char_spans"), len(row["text"]), split, row.get("sample_id"))
    try:
        validate_span_records(records)
    except ValueError as exc:
        raise ValueError(f"{split}: {exc}") from exc


def evaluate_spans(records, predictions, split="dev"):
    validate_gold(records, split)
    by_id = {}
    for row in predictions:
        if not isinstance(row, dict) or set(row) != {"sample_id", "predicted_char_spans"}:
            raise ValueError(f"{split}: invalid prediction {row!r}")
        key = row["sample_id"]
        if not isinstance(key, str) or not key.strip() or key in by_id:
            raise ValueError(f"{split}: invalid or duplicate prediction ID {key!r}")
        by_id[key] = row["predicted_char_spans"]
    ids = {r["sample_id"] for r in records}
    if ids != by_id.keys():
        raise ValueError(f"{split}: missing={sorted(ids - by_id.keys())}, extra={sorted(by_id.keys() - ids)}")

    true_tags, pred_tags = [], []
    scores, positive = [], []
    for row in records:
        key = row["sample_id"]
        length = len(row["text"])
        spans = by_id[key]
        _validate_intervals(spans, length, split, key)
        score = comment_f1(row["index_spans"], positions(spans))
        scores.append(score)
        if row["index_spans"]:
            positive.append(score)
        true_tags.extend(character_labels(length, row["char_spans"]))
        pred_tags.extend(character_labels(length, spans))

    return {
        **evaluate_classification(true_tags, pred_tags, BIO),
        "span_macro_f1": sum(scores) / len(scores),
        "span_f1_positive": sum(positive) / len(positive) if positive else None,
        "positive_count": len(positive),
        "sample_count": len(scores),
    }
