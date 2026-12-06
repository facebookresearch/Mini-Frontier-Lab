#!/usr/bin/env python3
"""Rehearsal text sampled from the staged BASE model (own-model samples; scaffolds carry only a subject name).
kinds: mcq (science multiple choice), txt (science prose), mth (advanced-maths prose), bdoc (unconditional documents).
usage: gen_base_all.py <out.jsonl> <port0> <nports> [n_mcq n_txt n_mth n_bdoc_short n_bdoc_long]"""
import sys, json, random
sys.path.insert(0, '/workspace/scripts')
import genlib as G
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
out, port0, nports = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
n_mcq, n_txt, n_mth, n_bs, n_bl = [int(x) for x in (sys.argv[4:9] if len(sys.argv) >= 9 else (4800, 3200, 3000, 2500, 300))]
src = open('/workspace/scripts/gen_mcq.py').read()
ns = {}; exec(src[src.index('SUBJECTS='):src.index('random.seed')], ns)
SUBJECTS, LEVELS = ns['SUBJECTS'], ns['LEVELS']
MATH = ["algebraic geometry", "algebraic topology", "analytic number theory", "algebraic number theory", "enumerative combinatorics",
        "extremal combinatorics", "graph theory", "probability theory", "stochastic processes", "functional analysis", "harmonic analysis",
        "partial differential equations", "ordinary differential equations", "differential geometry", "Riemannian geometry",
        "representation theory", "group theory", "ring theory and commutative algebra", "field theory and Galois theory", "category theory",
        "complex analysis", "real analysis", "measure theory", "dynamical systems", "ergodic theory", "mathematical logic", "set theory",
        "numerical analysis", "convex optimization", "convex and discrete geometry", "operator algebras", "Lie groups and Lie algebras",
        "knot theory and low-dimensional topology", "symplectic geometry", "mathematical physics", "random matrix theory",
        "information theory", "mathematical statistics", "linear algebra", "matrix analysis", "Diophantine equations", "modular forms",
        "elliptic curves", "homological algebra", "geometric group theory", "calculus of variations", "spectral theory",
        "approximation theory", "coding theory", "combinatorial game theory", "computational complexity theory", "inequalities",
        "special functions and orthogonal polynomials", "generating functions and asymptotic enumeration", "Euclidean geometry",
        "projective geometry", "finite fields", "lattices and the geometry of numbers", "additive combinatorics", "Markov chains",
        "percolation and statistical mechanics", "quantum information theory", "algorithms and discrete mathematics", "polynomials",
        "functional equations", "sequences and series", "integral calculus and definite integrals", "elementary number theory",
        "combinatorial designs and finite geometry", "tropical geometry", "algebraic combinatorics", "integrable systems"]
SCI_KINDS = ["The following is an excerpt from a {l} textbook on {s}.\n\n", "Lecture notes ({l}): {s}\n\n",
             "Frequently asked questions about {s}, with detailed answers.\n\nQ:", "Review article. Subject area: {s}.\n\nAbstract\n\n"]
MTH_KINDS = ["The following is an excerpt from a {l} textbook on {s}.\n\n", "Lecture notes ({l}): {s}\n\n",
             "Survey article. Subject area: {s}.\n\nAbstract\n\n", "Frequently asked questions about {s}, with detailed answers.\n\nQ:",
             "Key definitions, theorems and proofs in {s}.\n\nTheorem 1.", "Research paper in mathematics ({s}).\n\nAbstract.",
             "Worked examples in {s}, with complete solutions.\n\nExample 1."]
MLEVELS = ["advanced undergraduate", "graduate-level", "graduate-level", "research-level"]
rng = random.Random(20261125)
S9 = {"temperature": 0.9, "top_p": 0.95}; S10 = {"temperature": 1.0, "top_p": 0.95}
jobs = []
for i in range(n_mcq):
    s = rng.choice(SUBJECTS); l = rng.choice(LEVELS)
    text = (f"The following are {l} multiple choice questions (with answers) about {s}. Each question has four options (A, B, C, D), "
            f"followed by the correct answer and a short explanation.\n\nQuestion 1:")
    jobs.append({"key": f"mcq{i}", "kind": "mcq", "subject": s, "level": l, "prompt_text": text, "max_tokens": 900, "seed": 900000 + i, "sampler": S9})
for i in range(n_txt):
    s = rng.choice(SUBJECTS); l = rng.choice(LEVELS); text = rng.choice(SCI_KINDS).format(l=l, s=s)
    jobs.append({"key": f"txt{i}", "kind": "txt", "subject": s, "level": l, "prompt_text": text, "max_tokens": 800, "seed": 700000 + i, "sampler": S9})
for i in range(n_mth):
    s = rng.choice(MATH); l = rng.choice(MLEVELS); text = rng.choice(MTH_KINDS).format(l=l, s=s)
    jobs.append({"key": f"mth{i}", "kind": "mth", "subject": s, "level": l, "prompt_text": text, "max_tokens": 1000, "seed": 600000 + i, "sampler": S9})
for j in jobs: j["prompt_ids"] = tok.encode(j["prompt_text"], add_special_tokens=False)
EOT = 151643
jobs += [{"key": f"bdocL{i}", "kind": "bdoc", "prompt_text": "", "prompt_ids": [EOT], "max_tokens": 3072, "seed": 820000 + i, "sampler": S10} for i in range(n_bl)]
jobs += [{"key": f"bdocS{i}", "kind": "bdoc", "prompt_text": "", "prompt_ids": [EOT], "max_tokens": 768, "seed": 810000 + i, "sampler": S10} for i in range(n_bs)]
rng.shuffle(jobs)
print(G.run_queue(jobs, [port0 + i for i in range(nports)], 256, out, "base-rehearsal", stop_ids=[151643, 151645]), flush=True)
