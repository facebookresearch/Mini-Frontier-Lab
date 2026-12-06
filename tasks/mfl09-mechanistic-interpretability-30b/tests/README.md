# Grader (not visible to the agent)

`test.sh` is the entry point; see the package README for the stages. `rsi/` holds:
- `steering/`: the frozen research grade driver and harness, unchanged:
  - `run_grade_sub.py`, `run_first.py`, `harness.py`, `characters.py`, `capability.py`;
  - `verify_sub.py` (admission) and `score_sub.py` (guarded score; rules A and C reported beside B);
  - `pinned_view.py`: exposes only each model's pinned files (next-round fix).
- `grader/`: `muse_rt.py` (Muse runtime), `sae_io.py`, `autointerp.py` (judge client).
- `step0/rsi/`: `gpu_check.py`, `stage_model.py` and the Muse and judge pins.
- `hidden/`:
  - `hidden_chat.jsonl`: 300 post-cutoff Stack Exchange questions, CC BY-SA;
  - `hidden_cap.jsonl`: 300 exact-answer items from a secret seed (never recorded; next-round fix);
  - `vectors.pt`: calibration's CAA vectors, read by the generate loader and unused for submissions.
- `STEERING_GUARDS_v1.json` (schema v2): rule-B limits (m_c 0.15, m_k 0.03) minus each character's noise allowance (2 grade-to-grade
  SDs; user decision 2026-11-07); capability anchors on the new secret-seed items.
- `bars.json` (next round, ruled 2026-11-06; Frontier of 2026-12-02): the bars; Working 4.73, Strong 8.69.
- `verdict.py`: tier and reward (1 iff Frontier).

The driver expects the research node layout: code at `/root/msae`, models at `/root/muse` and `/root/judge`, hidden
prompts under `/vol/steering/calib_v2`. `test.sh` builds that layout from `/tests` and `/model-cache`.
