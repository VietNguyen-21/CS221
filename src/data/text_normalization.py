import re
import unicodedata

_ZERO_WIDTH_CHARS: frozenset[str] = frozenset({
    "\u200b",
    "\u200c",
    "\ufeff",
    "\u2060",
    "\u00ad",
    "\u200e",
    "\u200f",
})

_ALLOWED_CONTROL_WHITESPACE: frozenset[str] = frozenset({"\t", "\n", "\r"})
_ZWJ_CHAR: str = "\u200d"
_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")


def _is_emoji_joiner_context(text: str, index: int) -> bool:
    """Return whether a zero-width joiner connects non-ASCII emoji characters."""
    if index <= 0 or index >= len(text) - 1:
        return False
    prev_char = text[index - 1]
    next_char = text[index + 1]
    return ord(prev_char) > 127 and ord(next_char) > 127


def normalize_text_light(text: str) -> str:
    """Apply Unicode NFC normalization, strip control/zero-width chars, and collapse whitespace."""
    nfc_text = unicodedata.normalize("NFC", text)
    cleaned_chars: list[str] = []
    for idx, ch in enumerate(nfc_text):
        if ch in _ZERO_WIDTH_CHARS:
            continue
        if ch == _ZWJ_CHAR and not _is_emoji_joiner_context(nfc_text, idx):
            continue
        if unicodedata.category(ch) == "Cc" and ch not in _ALLOWED_CONTROL_WHITESPACE:
            continue
        cleaned_chars.append(ch)
    collapsed = _WHITESPACE_RE.sub(" ", "".join(cleaned_chars))
    return collapsed.strip()


def normalize_text_strong(text: str) -> str:
    """Apply light normalization, lowercase, remove Unicode punctuation, and collapse whitespace."""
    light_text = normalize_text_light(text).lower()
    without_punct = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch
        for ch in light_text
    )
    return _WHITESPACE_RE.sub(" ", without_punct).strip()
