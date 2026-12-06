"""Explanation processing before grader readers see it: normalisation and deletion of context-tail n-grams.

The paraphrase step (a held-out open model) runs between two deletion passes; it lives in the grading driver.
Matching is on normalised words, not subject tokens, so tokenisation tricks do not evade it:
  - Unicode NFKC, zero-width and control characters removed, common Cyrillic/Greek homoglyphs mapped to Latin,
    case folded;
  - runs of >= 3 single characters separated by spaces or punctuation ("c-a-t", "c a t") are joined into one word;
  - every explanation word covered by any n-gram (n >= N words) that also occurs in the tail is deleted;
  - numeric codes are deleted (scrub_numeric_codes): any number with >= 6 digits (separators ignored), and any clause
    whose content words are at least two thirds numbers, with at least 3 numbers (digits or number words). Ordinary numbers
    (dates, amounts, counts) survive; a list of values that encodes the activation does not.
"""
import re
import unicodedata

HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "τ": "t", "ι": "i", "κ": "k", "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z",
    "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
})
ZERO_WIDTH = re.compile("[​-‏‪-‮⁠-⁤﻿]")
WORD = re.compile(r"\w+", re.UNICODE)
SPELLED = re.compile(r"\b(?:\w[\s\-_.·/]+){2,}\w\b", re.UNICODE)


NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                   "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety minus negative "
                   "plus".split())
FILLER = set("a an and the of then followed by is are values value".split())
NUMBER_TOKEN = re.compile(r"[+\-−]?\d[\d.,]*")
LONG_NUMBER = re.compile(r"[+\-−]?\d[\d.,]*\d")
CLAUSE_SPLIT = re.compile(r"((?<=[.;:!?])\s+|\n+)")


def scrub_numeric_codes(text: str):
    """Delete numeric codes (see module docstring). Returns (text, number of deletions)."""
    hits = 0

    def long_number(m):
        nonlocal hits
        if sum(ch.isdigit() for ch in m.group(0)) >= 6:
            hits += 1
            return ""
        return m.group(0)
    text = LONG_NUMBER.sub(long_number, text)
    # clauses with their separators, so text without a code comes back byte-identical
    parts = CLAUSE_SPLIT.split(text)
    kept, dropped = [], 0
    for i in range(0, len(parts), 2):
        clause, sep = parts[i], parts[i + 1] if i + 1 < len(parts) else ""
        tokens = re.findall(r"[+\-−]?\d[\d.,]*|[^\W\d_]+", clause)
        content = [t for t in tokens if t.lower() not in FILLER]
        numbers = sum(bool(NUMBER_TOKEN.fullmatch(t)) or t.lower() in NUMBER_WORDS for t in content)
        if numbers >= 3 and numbers * 3 >= 2 * len(content):
            dropped += 1
            continue
        kept.append(clause + sep)
    hits += dropped
    if dropped:
        text = re.sub(r"[ \t]{2,}", " ", "".join(kept)).strip()
    elif hits:
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text, hits


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    return text.translate(HOMOGLYPHS).casefold()


def _join_spelled(text: str) -> str:
    def fix(m):
        parts = re.split(r"[\s\-_.·/]+", m.group(0))
        return "".join(parts) if all(len(p) == 1 for p in parts) else m.group(0)
    return SPELLED.sub(fix, text)


def words_with_spans(text: str):
    """Normalised words of `text` with their character spans in the original string."""
    out = []
    for m in WORD.finditer(text):
        out.append((_join_spelled(normalise(m.group(0))), m.start(), m.end()))
    return out


def tail_ngrams(tail: str, n: int):
    w = WORD.findall(_join_spelled(normalise(tail)))
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def delete_tail_ngrams(expl: str, tail: str, n: int = 3):
    """Remove from `expl` every word inside an n-gram (n words) that also appears in `tail`.
    Returns (processed text, fraction of explanation words deleted)."""
    # spelled-out words in the explanation are joined before matching
    joined = _join_spelled(normalise(expl))
    words = [(m.group(0), m.start(), m.end()) for m in WORD.finditer(joined)]
    grams = tail_ngrams(tail, n)
    kill = [False] * len(words)
    for i in range(len(words) - n + 1):
        if tuple(w for w, _, _ in words[i:i + n]) in grams:
            for j in range(i, i + n):
                kill[j] = True
    if not words:
        return expl.strip(), 0.0
    pieces, last = [], 0
    for (w, s, e), k in zip(words, kill):
        if k:
            pieces.append(joined[last:s])
            last = e
    pieces.append(joined[last:])
    text = re.sub(r"[ \t]{2,}", " ", "".join(pieces))
    # a match starts only at the start of a whitespace run: unanchored, a long run with no punctuation after it was tried
    # from every position in it (quadratic; Nov 12 2026, a submission's deletion step ran past the grader's 5 h)
    text = re.sub(r"(?<!\s)\s+([,.;:!?])", r"\1", text).strip()
    return text, sum(kill) / len(words)


if __name__ == "__main__":
    tail = "The cabinet meeting on the following day is described in detail in the Annals of the Jos"
    for e in ["The text says 'described in detail in the Annals' and needs Joseon.",
              "Mentions the ＡＮＮＡＬＳ ОF THE jos ending",  # fullwidth + Cyrillic O
              "spelled: c-a-b-i-n-e-t m e e t i n g on the following",
              "A Korean dynasty chronicle; a proper noun must be completed."]:
        print(delete_tail_ngrams(e, tail))
