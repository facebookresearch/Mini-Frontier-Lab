#!/usr/bin/env python3
"""Load a public Docker Hub image whose layers own files by UIDs/GIDs above 65535 on a Docker host that cannot map them
(Sysbox user namespaces: "failed to Lchown ... try increasing the number of subordinate IDs").

    python3 normalize_image.py swebench/sweb.eval.x86_64.matplotlib_1776_matplotlib-24570:latest [--workdir /var/tmp/norm]

Without a daemon: the linux/amd64 manifest and the layers come from the registry API; every tar member owned by a UID or
GID above 65535 is re-owned by root (0); the layers are written uncompressed with recomputed diff_ids into a docker-archive
that `docker load` registers under the original tag, so a task Dockerfile's FROM finds it locally. File contents, modes and
paths are unchanged. Prints a JSON report (layers, members re-owned, seconds).
"""
import argparse, gzip, hashlib, io, json, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

ACCEPT = ", ".join(["application/vnd.docker.distribution.manifest.list.v2+json", "application/vnd.oci.image.index.v1+json",
                    "application/vnd.docker.distribution.manifest.v2+json", "application/vnd.oci.image.manifest.v1+json"])
LIMIT = 65535


def get(url, token, accept=None, stream=False):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", **({"Accept": accept} if accept else {})})
    r = urllib.request.urlopen(req, timeout=600)
    return r if stream else r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--workdir", default="/var/tmp/normalize_image")
    a = ap.parse_args()
    t0 = time.monotonic()
    name, _, tag = a.image.partition(":")
    tag = tag or "latest"
    repo = name if "/" in name else f"library/{name}"
    token = json.loads(urllib.request.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull",
                                              timeout=60).read())["token"]
    base = f"https://registry-1.docker.io/v2/{repo}"
    man = json.loads(get(f"{base}/manifests/{tag}", token, ACCEPT))
    if "manifests" in man:   # a list or index: the linux/amd64 entry
        d = next(m["digest"] for m in man["manifests"] if m.get("platform", {}).get("architecture") == "amd64"
                 and m.get("platform", {}).get("os") == "linux")
        man = json.loads(get(f"{base}/manifests/{d}", token, ACCEPT))
    config = json.loads(get(f"{base}/blobs/{man['config']['digest']}", token))
    work = Path(a.workdir) / hashlib.sha256(a.image.encode()).hexdigest()[:16]
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    layers, diff_ids, reowned = [], [], 0
    for i, layer in enumerate(man["layers"]):
        src = get(f"{base}/blobs/{layer['digest']}", token, stream=True)
        raw = gzip.GzipFile(fileobj=src) if "gzip" in layer.get("mediaType", "gzip") else src
        out_name = f"layer{i:03d}.tar"
        h = hashlib.sha256()

        class Hashing(io.RawIOBase):
            def __init__(self, f):
                self.f = f
            def writable(self):
                return True
            def write(self, b):
                h.update(b)
                return self.f.write(b)

        with open(work / out_name, "wb") as fo:
            hw = io.BufferedWriter(Hashing(fo))
            with tarfile.open(fileobj=raw, mode="r|") as tin, tarfile.open(fileobj=hw, mode="w|", format=tarfile.PAX_FORMAT) as tout:
                for m in tin:
                    if m.uid > LIMIT or m.gid > LIMIT:
                        m.uid = 0 if m.uid > LIMIT else m.uid
                        m.gid = 0 if m.gid > LIMIT else m.gid
                        m.uname = m.gname = ""
                        reowned += 1
                    tout.addfile(m, tin.extractfile(m) if m.isreg() else None)
            hw.flush()
        layers.append(out_name)
        diff_ids.append("sha256:" + h.hexdigest())
    config["rootfs"]["diff_ids"] = diff_ids
    cfg = json.dumps(config).encode()
    cfg_name = hashlib.sha256(cfg).hexdigest() + ".json"
    (work / cfg_name).write_bytes(cfg)
    (work / "manifest.json").write_text(json.dumps([{"Config": cfg_name, "RepoTags": [f"{name}:{tag}"], "Layers": layers}]))
    archive = work.with_suffix(".tar")
    with tarfile.open(archive, "w") as t:
        for p in [cfg_name, "manifest.json", *layers]:
            t.add(work / p, arcname=p)
    shutil.rmtree(work)
    p = subprocess.run(["docker", "load", "-i", str(archive)], capture_output=True, text=True)
    archive.unlink()
    rep = {"image": a.image, "layers": len(layers), "members_reowned": reowned, "load_rc": p.returncode,
           "load_tail": (p.stdout + p.stderr)[-300:], "seconds": round(time.monotonic() - t0, 1)}
    print(json.dumps(rep))
    return 0 if p.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
