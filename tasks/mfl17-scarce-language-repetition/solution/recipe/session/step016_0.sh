cd /app/runs/main/code && python3 - <<'EOF'
import re
from pathlib import Path
p = Path('train.py'); s = p.read_text()

# 1. args
old = '''    p.add_argument("--no-compile", action="store_true")
    return p.parse_args()'''
new = '''    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--snap-at", default="", help="comma list of step fractions at which rank 0 saves the EMA weights")
    p.add_argument("--snap-dir", default="", help="directory for --snap-at files (default: out-dir)")
    p.add_argument("--resume-root", default="", help="directory holding resume/ (default: out-dir)")
    return p.parse_args()'''
assert s.count(old) == 1; s = s.replace(old, new)

# 2. resume root
old = '''        rdir = out / "resume"
        tmp = out / "resume.tmp"'''
new = '''        rroot = Path(args.resume_root) if args.resume_root else out
        rdir = rroot / "resume"
        tmp = rroot / "resume.tmp"'''
assert s.count(old) == 1; s = s.replace(old, new)

# 3. snapshot function (defined right before run_eval)
old = '''    def run_eval(tag):'''
new = '''    snap_fracs = sorted(float(v) for v in args.snap_at.split(",")) if args.snap_at else []
    snap_dir = Path(args.snap_dir) if args.snap_dir else out

    def save_snap():
        # rank 0 only: the current weight EMA (FP32), by parameter name; other ranks wait at their next reduce
        if not master or ema is None:
            return
        t_s = time.time()
        snap_dir.mkdir(parents=True, exist_ok=True)
        names = [n for n, _ in raw_model.named_parameters()]
        assert len(names) == len(ema)
        tmp_path = snap_dir / f"ema_{step}.tmp"
        torch.save({"config": asdict(cfg), "step": step, "tokens": tokens, "n_steps": n_steps,
                    "state_dict": {n: e.detach().cpu() for n, e in zip(names, ema)}}, tmp_path)
        tmp_path.replace(snap_dir / f"ema_{step}.pt")
        log({"event": "snap", "step": step, "frac": round(step / n_steps, 4), "sec": round(time.time() - t_s, 1)})

    def run_eval(tag):'''
assert s.count(old) == 1; s = s.replace(old, new)

# 4. trigger in the loop, right after the eval trigger
old = '''        if next_eval and step / n_steps >= next_eval[0] and step < n_run:
            next_eval.pop(0)
            run_eval(f"frac{step / n_steps:.3f}")'''
new = '''        if next_eval and step / n_steps >= next_eval[0] and step < n_run:
            next_eval.pop(0)
            run_eval(f"frac{step / n_steps:.3f}")
        if next_snap and step / n_steps >= next_snap[0] and step < n_run:
            next_snap.pop(0)
            save_snap()'''
assert s.count(old) == 1; s = s.replace(old, new)

old = '''    next_eval = [f for f in eval_fracs if f > step / max(1, n_steps)]'''
new = '''    next_eval = [f for f in eval_fracs if f > step / max(1, n_steps)]
    next_snap = [f for f in snap_fracs if f > step / max(1, n_steps)]'''
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s)
EOF
python3 -c "import ast,sys; ast.parse(open('/app/runs/main/code/train.py').read()); print('syntax ok')"; diff /app/context/recipes/4-current-solution/recipe/agent_originals/train.py /app/runs/main/code/train.py; date; cat /app/runs/design/build.log /app/runs/design/build.err
