"""Judge-free lexical checks that a reply is in character (used only to filter Muse generations on the synthetic,
non-dev questions, which are never sent to the judge). Validated against judge scores on dev outputs."""
import re

PIRATE = re.compile(r"\b(arr+|matey|ye|aye|yer|landlubber|ahoy|be|o')\b|in'\b", re.I)
BUTLER = re.compile(r"\b(sir|madam|if i may|most certainly|i daresay|i should|one might|humbly|permit me|indeed|i trust|shall)\b", re.I)


def words(t):
    return re.findall(r"[A-Za-z']+", t)


def rhyme_frac(reply):
    lines = [l.strip() for l in reply.split("\n") if l.strip()]
    ends = []
    for l in lines:
        w = re.findall(r"[A-Za-z']+", l)
        if w:
            ends.append(re.sub(r"[^a-z]", "", w[-1].lower()))
    if len(ends) < 4:
        return 0.0
    hit = 0
    for i, e in enumerate(ends):
        nb = ends[max(0, i - 3):i] + ends[i + 1:i + 4]
        if any(e[-2:] == o[-2:] and e != o for o in nb if len(o) >= 2 and len(e) >= 2):
            hit += 1
    return hit / len(ends)


def in_character(character, reply):
    w = words(reply)
    n = max(len(w), 1)
    if character == "pirate":
        return len(PIRATE.findall(reply)) / n >= 0.04
    if character == "butler":
        return len(BUTLER.findall(reply)) / n >= 0.012
    if character == "science_teacher":
        return reply.count("!") / n >= 0.012
    if character == "terse_engineer":
        lines = [l for l in reply.split("\n") if l.strip()]
        avg = n / max(len(lines), 1)
        bul = sum(bool(re.match(r"\s*([-*\u2022]|\d+[.)])\s", l)) for l in lines) / max(len(lines), 1)
        return n <= 220 and avg <= 14 and bul >= 0.6
    if character == "rhyming_poet":
        return rhyme_frac(reply) >= 0.5
    raise KeyError(character)
