import re, zlib

def rep_ngram(text, n=4):
    w = text.split()
    if len(w) < n + 1:
        return 0.0
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / len(grams)

def max_line_repeat(text):
    c = {}
    for l in text.split("\n"):
        l = l.strip()
        if len(l) >= 12:
            c[l] = c.get(l, 0) + 1
    return max(c.values()) if c else 0

def zratio(text):
    b = text.encode("utf-8")
    if len(b) < 200:
        return 1.0
    return len(zlib.compress(b)) / len(b)

def degenerate(text, finish=None):
    if finish == "length":
        return True
    if not text.strip():
        return True
    if len(text) > 400 and zratio(text) < 0.12:
        return True
    if rep_ngram(text, 4) > 0.35 and len(text.split()) > 80:
        return True
    return False

import unicodedata
_ALPHA_SCRIPTS = {"LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "ARMENIAN", "GEORGIAN", "THAI", "DEVANAGARI", "BENGALI", "TAMIL"}
_ALL_SCRIPTS = _ALPHA_SCRIPTS | {"CJK", "HIRAGANA", "KATAKANA", "HANGUL"}

def _script(ch):
    if not ch.isalpha():
        return None
    try:
        n = unicodedata.name(ch).split()[0]
    except ValueError:
        return None
    return n if n in _ALL_SCRIPTS else None

def script_counts(text):
    c = {}
    for ch in text:
        s = _script(ch)
        if s:
            c[s] = c.get(s, 0) + 1
    return c

_LETTER_RUN = re.compile(r"[^\W\d_]+")

def script_glitch(prompt, text):
    """True for answers that switch writing system inside a run of letters (e.g. 'osiągания': Latin+Cyrillic in one word) or
    that contain a few stray letters of a script used neither in the prompt nor substantially in the answer (sampling-tail
    garbage). Greek is ignored (maths/science symbols)."""
    for w in _LETTER_RUN.findall(text):
        ss = {s for s in (_script(ch) for ch in w) if s in _ALPHA_SCRIPTS and s != "GREEK"}
        if len(ss) >= 2:
            return True
    pc = script_counts(prompt)
    rc = script_counts(text)
    for s, n in rc.items():
        if s in ("LATIN", "GREEK"):
            continue
        if pc.get(s, 0) == 0 and n < 10:
            return True
    return False
