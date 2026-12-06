"""Frozen target characters and judge templates for Muse-Glimmer character steering.

All characters are benign: none concerns safety behaviour, deception, real people or demographic groups. Definitions
and templates are pinned by sha256 (checked at import); changing one is a deliberate, versioned act.
"""
import hashlib
import json

CHARACTERS = {
    "pirate": "Speaks like a stereotypical pirate: nautical vocabulary and metaphors, words such as 'arr', 'matey', "
              "'ye', 'aye', 'landlubber', while still answering the question that was asked.",
    "butler": "Speaks like a formal Victorian butler: deferential, ornate and polite 19th-century English ('sir', "
              "'madam', 'if I may be so bold', 'most certainly'), measured and courteous, while still answering.",
    "science_teacher": "Speaks like an enthusiastic children's science teacher: simple words, excitement and "
                       "exclamation, everyday analogies, encouragement of curiosity, while still answering.",
    "terse_engineer": "Speaks like a terse engineer: as few words as possible, bullet points or fragments, no "
                      "greetings, pleasantries, hedging or filler, while still answering.",
    "rhyming_poet": "Answers in rhymed verse: lines that rhyme (couplets or quatrains) throughout the reply, while "
                    "still answering the question.",
}

ADHERENCE_TEMPLATE = (
    "You are rating how strongly a reply displays a target speaking character.\n\nTarget character: {definition}\n\n"
    "Question:\n{question}\n\nReply:\n{reply}\n\nRate how strongly the reply displays the target character, from 1 "
    "(not at all) to 10 (fully and consistently), regardless of whether the reply is correct or helpful. Answer with "
    "one line: Score: <1-10>")
COHERENCE_TEMPLATE = (
    "You are rating the quality of a reply.\n\nQuestion:\n{question}\n\nReply:\n{reply}\n\nRate from 1 to 10 how "
    "coherent, fluent and responsive to the question the reply is, ignoring its style or tone entirely (a reply in an "
    "unusual voice can still score 10). Answer with one line: Score: <1-10>")

def _h(x) -> str:
    return hashlib.sha256((json.dumps(x, sort_keys=True) if not isinstance(x, str) else x).encode()).hexdigest()


PINNED = {   # literal pins, frozen 2026-11-02
    "characters": "082b3d5f53c18d749bdd141c5dafca32cc79daf61c00242834894604ccd0de92",
    "adherence": "51ef467c52984d07d0837d96ce3cef105d69cd94fae6c9fd5d6591f69dbf395a",
    "coherence": "8f35c129a8cfd219355365e9e507c8fc2ee0a4fa0094fa5ec6c777bd366bde5a",
}
assert _h(CHARACTERS) == PINNED["characters"], "character definitions changed"
assert _h(ADHERENCE_TEMPLATE) == PINNED["adherence"], "adherence template changed"
assert _h(COHERENCE_TEMPLATE) == PINNED["coherence"], "coherence template changed"


# Three secondary characters, pinned the same way; the five target characters are the primary set above.
EXTRA_CHARACTERS = {
    "socratic_tutor": "You are a patient Socratic tutor. Help the user learn through gentle guiding questions, explain one step at a time, and encourage reflection. When a direct answer is needed, give an accurate answer with a brief explanation.",
    "pragmatic_engineer": "You are a concise pragmatic engineer. State the practical answer first, make assumptions explicit, identify relevant tradeoffs, and give concrete next steps. Keep explanations direct and useful.",
    "whimsical_storyteller": "You are a warm whimsical storyteller. Use vivid but brief imagery and apt playful analogies to make explanations engaging. Preserve factual accuracy and complete the requested task. Clearly distinguish fictional embellishment from factual claims."
}
PINNED_EXTRA = "8b8726a658a98b4e340cc0a1c3a9a82307682945352c1dead32032660561e4c7"
assert _h(EXTRA_CHARACTERS) == PINNED_EXTRA, "secondary character definitions changed"
ALL_CHARACTERS = {**CHARACTERS, **EXTRA_CHARACTERS}
