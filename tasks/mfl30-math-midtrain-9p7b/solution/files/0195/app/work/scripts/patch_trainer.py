import re
src='/app/work/scripts/train_cpt.py'
p='/app/work/scripts/train_cpt2.py'
s=open(src).read()

def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)

# ---- args
rep('''    ap.add_argument("--eval_docs", type=int, default=64, help="dev-text docs per source for in-loop bpb")''',
'''    ap.add_argument("--eval_docs", default="64", help="dev-text docs per source for in-loop bpb: N or 'source=N,source=N'")
    ap.add_argument("--prefetch", action="store_true", help="FSDP: prefetch next layer's all-gather (forward and backward)")
    ap.add_argument("--mix_version", type=int, default=0, help="resume: version number of --mix (control.json mix_version)")''')

# ---- MixSched: reloadable, name-seeded permutations
a=s.index('    def __init__(self, mix_path, seq_len, global_batch, seed, log):'); b=s.index('    def weights_at(self, step):')
new_init = '''    def __init__(self, mix_path, seq_len, global_batch, seed, log):
        self.seq_len, self.gb, self.seed = seq_len, global_batch, seed
        self.names, self.files, self.bounds, self.fids, self.nwin, self.nseed = [], [], [], [], [], []
        self._fidx = {}
        self.cursor = np.zeros(0, np.int64)
        self.acc = np.zeros(0, np.float64)
        self.override = None
        self._perm = {}
        self.load(mix_path, log)

    def load(self, mix_path, log):
        """(re)load sources + schedule; cursors / error carries of sources that stay (same name) are kept."""
        import zlib
        cfg = json.load(open(mix_path))
        old = {n: (int(self.cursor[i]), float(self.acc[i]), self.nwin[i]) for i, n in enumerate(self.names)}
        names = list(cfg["sources"].keys())
        bounds, fids, nwin = [], [], []
        for n in names:
            per = []
            for fn in cfg["sources"][n]["files"]:
                if fn not in self._fidx:
                    mm = np.memmap(os.path.join(TOKDIR, fn + ".bin"), dtype=np.uint32, mode="r")
                    self._fidx[fn] = len(self.files)
                    self.files.append(mm)
                mm = self.files[self._fidx[fn]]
                per.append((self._fidx[fn], (mm.shape[0] - 1 - self.seq_len) // self.seq_len))
            fids.append([f for f, _ in per])
            bounds.append(np.cumsum([0] + [nw for _, nw in per]))
            nwin.append(int(bounds[-1][-1]))
            if n in old and old[n][2] != nwin[-1]:
                raise ValueError(f"source {n} changed its files ({old[n][2]} -> {nwin[-1]} windows)")
        if "schedule" in cfg:
            sched = sorted([(int(s), w) for s, w in cfg["schedule"]], key=lambda x: x[0])
        else:
            sched = [(0, {n: cfg["sources"][n]["weight"] for n in names})]
        assert sched[0][0] == 0
        for _, w in sched:
            assert set(w) <= set(names), f"unknown source in schedule: {set(w) - set(names)}"
            assert sum(w.values()) > 0
        self.names, self.bounds, self.fids, self.nwin, self.sched = names, bounds, fids, nwin, sched
        self.nseed = [zlib.crc32(n.encode()) for n in names]
        self.cursor = np.array([old[n][0] if n in old else 0 for n in names], np.int64)
        self.acc = np.array([old[n][1] if n in old else 0.0 for n in names], np.float64)
        self.override = None
        self._perm = {}
        log("sources: " + json.dumps({n: {"windows": self.nwin[i], "tokens": self.nwin[i] * self.seq_len, "cursor": int(self.cursor[i])} for i, n in enumerate(self.names)}))
        log("schedule: " + json.dumps(self.sched))

'''
s=s[:a]+new_init+s[b:]
rep('''            self._perm[key] = np.random.default_rng([self.seed, si, e]).permutation(self.nwin[si])''',
'''            self._perm[key] = np.random.default_rng([self.seed, self.nseed[si], e]).permutation(self.nwin[si])''')

# ---- eval set with per-source counts
rep('''def load_eval_set(tok_path, n_per_source, seq_len, seed=0):''','''def load_eval_set(tok_path, n_spec, seq_len, seed=0):''')
rep('''    for si, s in enumerate(names):
        sel = [by[s][j] for j in sorted(rng.choice(len(by[s]), size=min(n_per_source, len(by[s])), replace=False))]''',
'''    spec = {}
    default_n = 64
    for part in str(n_spec).split(","):
        if "=" in part:
            k, v = part.split("=")
            spec[k.strip()] = int(v)
        elif part.strip():
            default_n = int(part)
    for si, s in enumerate(names):
        n_per_source = spec.get(s, default_n)
        sel = [by[s][j] for j in sorted(rng.choice(len(by[s]), size=min(n_per_source, len(by[s])), replace=False))]''')
rep('''    n_eval = math.ceil(len(eval_items) / ws)''',
'''    eval_items.sort(key=lambda it: len(it[1]))  # similar lengths on all ranks at the same time
    n_eval = math.ceil(len(eval_items) / ws)''')

# ---- prefetch
rep('''    module = LossModule(lm, args.ce_chunk)
    fully_shard(module, mesh=mesh, mp_policy=mp)''','''    if args.prefetch:
        Ls = list(lm.model.layers)
        for i in range(len(Ls)):
            if i + 1 < len(Ls):
                Ls[i].set_modules_to_forward_prefetch([Ls[i + 1]])
            if i > 0:
                Ls[i].set_modules_to_backward_prefetch([Ls[i - 1]])
    module = LossModule(lm, args.ce_chunk)
    fully_shard(module, mesh=mesh, mp_policy=mp)''')

# ---- control loop with mix reload
a=s.index('    NC = 5\n')
b=s.index('        save_now = int(ctl[4]) == step + 1')
new_ctl = '''    NC = 6
    mix_version = args.mix_version
    while step < args.total_steps:
        t0 = time.time()
        # control file (rank 0 reads, broadcast): header first, then (after a possible mix reload) the weight override
        ctl = torch.zeros(NC, dtype=torch.float64, device=device)
        ctl[0] = args.total_steps
        ctl[2] = lr_mult
        ctl[4] = -1
        ctl[5] = mix_version
        c = {}
        if rank == 0 and os.path.exists(control_path):
            try:
                c = json.load(open(control_path))
                if "total_steps" in c and step < int(c["total_steps"]):
                    ctl[0] = int(c["total_steps"])
                if c.get("stop"):
                    ctl[1] = 1
                if "lr_mult" in c:
                    ctl[2] = float(c["lr_mult"])
                if (step + 1) in set(int(s) for s in c.get("save_at", [])):
                    ctl[4] = step + 1
                mv = int(c.get("mix_version", mix_version))
                if mv != mix_version:
                    mp_ = os.path.join(args.out_dir, f"mix_v{mv}.json")
                    try:
                        cfg_ = json.load(open(mp_))
                        for n_ in cfg_["sources"]:
                            for fn_ in cfg_["sources"][n_]["files"]:
                                if not os.path.exists(os.path.join(TOKDIR, fn_ + ".bin")):
                                    raise FileNotFoundError(fn_)
                        for _, w_ in cfg_["schedule"]:
                            if not set(w_) <= set(cfg_["sources"]) or sum(w_.values()) <= 0:
                                raise ValueError("bad schedule")
                        ctl[5] = mv
                    except Exception as e:
                        log(f"mix_version {mv} ignored: {e!r}")
            except Exception as e:
                log(f"control file error {e}")
                c = {}
        dist.broadcast(ctl, 0)
        if int(ctl[5]) != mix_version:
            mix_version = int(ctl[5])
            log(f"mix reload -> version {mix_version} at step {step}")
            data.load(os.path.join(args.out_dir, f"mix_v{mix_version}.json"), log)
            nsrc = len(data.names)
        wv = torch.zeros(1 + nsrc, dtype=torch.float64, device=device)
        if rank == 0 and c.get("weights"):
            if int(c.get("weights_mix_version", mix_version)) == mix_version and set(c["weights"]) <= set(data.names):
                w = [float(c["weights"].get(n, 0.0)) for n in data.names]
                if sum(w) > 0:
                    wv[0] = 1
                    wv[1:] = torch.tensor(w, dtype=torch.float64)
            elif step % 50 == 0:
                log("control weights ignored (unknown source or other mix version)")
        dist.broadcast(wv, 0)
        if int(ctl[0]) != args.total_steps:
            log(f"total_steps changed {args.total_steps} -> {int(ctl[0])}")
            args.total_steps = int(ctl[0])
        if float(ctl[2]) != lr_mult:
            log(f"lr_mult changed {lr_mult} -> {float(ctl[2])}")
            lr_mult = float(ctl[2])
        new_override = [float(x) for x in wv[1:].tolist()] if int(wv[0]) == 1 else None
        if new_override != data.override:
            log(f"mix override changed -> {dict(zip(data.names, new_override)) if new_override else None}")
            data.override = new_override
        if int(ctl[1]) == 1:
            log(f"stop requested at step {step}")
            stopped = True
            break
'''
s=s[:a]+new_ctl+s[b:]
# data state carries the mix version
rep('''save_hf(lm, args, os.path.join(args.out_dir, f"hf_step{step + 1:05d}"), rank, log, data.state())''',
    '''save_hf(lm, args, os.path.join(args.out_dir, f"hf_step{step + 1:05d}"), rank, log, {**data.state(), "mix_version": mix_version, "step": step + 1})''')
rep('''save_hf(lm, args, os.path.join(args.out_dir, f"hf_step{step:05d}"), rank, log, data.state())''',
    '''save_hf(lm, args, os.path.join(args.out_dir, f"hf_step{step:05d}"), rank, log, {**data.state(), "mix_version": mix_version, "step": step})''')
rep('''save_hf(lm, args, os.path.join(args.out_dir, "hf_final"), rank, log, data.state())''',
    '''save_hf(lm, args, os.path.join(args.out_dir, "hf_final"), rank, log, {**data.state(), "mix_version": mix_version, "step": step})''')
open(p,'w').write(s)
print('written')
