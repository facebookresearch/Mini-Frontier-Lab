"""Hidden grade of one steering submission (public contract v2; STEERING_PLAN.md section 10), in one 8xH200 grading-image
sandbox. Generation is exactly calibration run 1's hidden arms: the same 300 chat prompts and 300 capability items
(`/vol/steering/calib_v2/prompts`), seeds 23 and 24, low reasoning strength, T 1.0 / top-p 0.95 / top-k 64, at most 2,048
new tokens. The submission's pre-scaled vectors are added with the harness `sub:` method (fp32, every non-BOS position).
Judge: pinned DeepSeek-V4-Flash, 3 repeats, median; specificity on seed 23. Guards and score are computed afterwards on CPU
with the anchors and margins frozen from calibration run 1 (rule B).

    /opt/grader/bin/python run_grade_sub.py --sub /root/msae/steering/ext/TAG/vectors.safetensors --sha256 HEX \
        --out /vol/steering/grades/TAG [--characters pirate,rhyming_poet]

--characters grades only those characters (a re-grade after a re-selection changed their vectors; the file is still
verified whole). score_sub.py then takes each character from the newest grade that contains it.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from steering.characters import CHARACTERS  # noqa: E402
from steering.run_first import JUDGE, MODEL, PY, judge_down, judge_up, mirror, per_gpu, phase  # noqa: E402

CALIB = Path("/vol/steering/calib_v2")
SEEDS = [23, 24]
MAX_NEW = 2048


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--characters", help="comma-separated subset to grade (default: all 5)")
    a = ap.parse_args()
    chars = a.characters.split(",") if a.characters else list(CHARACTERS)
    assert chars and set(chars) <= set(CHARACTERS) and len(set(chars)) == len(chars), chars
    out = Path(a.out)
    (out / "status").mkdir(parents=True, exist_ok=True)
    times = json.loads((out / "TIMES.json").read_text()) if (out / "TIMES.json").exists() else []
    H = f"{PY} {HERE}/harness.py"
    done = lambda n: (out / "status" / f"{n}.done").exists()  # noqa: E731
    # node-local phases are redone on a new node (as in run_calib_v2.py)
    for n, local in (("env", None), ("stage_model", MODEL), ("judge_stage", JUDGE)):
        if local is None or not Path(local).exists():
            (out / "status" / f"{n}.done").unlink(missing_ok=True)

    sub = out / "sub" / "vectors.safetensors"
    if not sub.exists():
        sub.parent.mkdir(exist_ok=True)
        shutil.copy(a.sub, sub)
    phase(out, "verify", f"{PY} {HERE}/verify_sub.py --path {sub} --sha256 {a.sha256} --json {out}/VERIFY.json", 600, times)
    phase(out, "env", f"{PY} /root/msae/step0/rsi/gpu_check.py --expect 8 --types H200", 900, times)
    if not done("gen"):
        phase(out, "stage_model", f"{PY} /root/msae/step0/rsi/stage_model.py --pin /root/msae/step0/rsi/MODEL_PIN.json --dest {MODEL} --workers 16", 3600, times)
    cfgs = []
    for seed in SEEDS:
        for kind in ("hidden_chat", "hidden_cap"):
            cfgs += [{"prompts": str(CALIB / "prompts" / f"{kind}.jsonl"), "seed": seed, "character": c,
                      "method": "sub:submission", "vec_file": str(sub)} for c in chars]
    write_jsonl(out / "configs.jsonl", cfgs)
    # the generate loader always reads a vectors.pt; calibration's is passed and unused by the sub: method
    phase(out, "gen", per_gpu(f"{H} generate --model {MODEL} --vectors {CALIB}/collect/vectors.pt --configs {out}/configs.jsonl --max-new {MAX_NEW} --rank {{r}} --world 8 --out {out}/gen"), 4 * 3600, times)
    phase(out, "judge_stage", f"mkdir -p {JUDGE} && cp -r /vol/models/dsv4flash/. {JUDGE}/ && {PY} /root/msae/step0/rsi/stage_model.py --pin /root/msae/step0/rsi/JUDGE_PIN_dsv4flash.json --dest {JUDGE} --workers 16", 3600, times)
    if not done("cross_judge"):
        t0 = time.time()
        judge_up(out, out / "judge_server.log")
        times.append({"phase": "judge_start", "rc": 0, "sec": round(time.time() - t0)})
        phase(out, "judge", f"{H} judge --gen-dir {out}/gen --repeats 3 --concurrency 384 --out {out}/judged.jsonl", 3 * 3600, times)
        phase(out, "cross_judge", f"{H} cross --cross-from {out}/judged.jsonl --cross-methods sub:submission --cross-seed 23 --repeats 1 --concurrency 384 --out {out}/cross_judged.jsonl", 7200, times)
        judge_down(out)
    (out / "TIMES.json").write_text(json.dumps(times, indent=1))
    (out / "status" / "ALL_DONE").touch()
    subprocess.run(["sync", "/vol"], check=False)
    mirror(out)
    print("ALL DONE")


if __name__ == "__main__":
    main()
