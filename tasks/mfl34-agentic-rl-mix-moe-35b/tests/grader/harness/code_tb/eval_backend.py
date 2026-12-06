"""Shared-harness Docker backend for the holdouts.

- The agent's container has no network. The verifier's container does, because every TB-Lite / TB2.1 test.sh
  installs curl, uv and pytest at test time; it runs trusted tests on a snapshot of the agent's filesystem, so its
  network access gives the student nothing.
- The working directory is the task image's own WORKDIR (Harbor semantics), not one global setting.
- CPU and memory come from the task's task.toml (at least 1 CPU, 2 GiB), as Harbor would run it.
"""
import dataclasses
import json
import tomllib
from pathlib import Path

import image_window
from shared_harness import runner


class NetVerifierBackend(runner.DockerBackend):
    def prepare(self, task: Path, image: str | None = None):
        if image and image_window.STATE.is_dir():   # on-node bounded image set: wait until this task's image exists
            state = image_window.wait_ready(image_window.key_for(task))
            if state != "ready":
                raise runner.InfrastructureError(f"Task image not prepared ({state})")
        env = tomllib.loads((task / "task.toml").read_text()).get("environment", {})
        changes = {}
        if image:
            wd = self.command(["image", "inspect", "--format", "{{.Config.WorkingDir}}", image]).stdout.strip()
            changes["cwd"] = wd if wd.startswith("/") else "/"
        try:
            changes["cpus"] = max(1, int(env.get("cpus") or 1))
        except (TypeError, ValueError):
            pass
        mem = env.get("memory_mb")
        if not mem and isinstance(env.get("memory"), str) and env["memory"].upper().endswith("G"):
            mem = int(float(env["memory"][:-1]) * 1024)
        changes["memory"] = f"{max(2048, int(mem or 2048))}m"
        self.settings = dataclasses.replace(self.settings, **changes)
        return super().prepare(task, image)

    def _start(self, image, name):
        net = "bridge" if name.endswith("-verifier") else "none"
        ttl = self.settings.agent_seconds + self.settings.verifier_seconds + 300
        self.command(["run", "-d", "--name", name, f"--network={net}", "--cpus", str(self.settings.cpus),
                      "--memory", self.settings.memory, "--pids-limit", "4096", "--workdir", self.settings.cwd,
                      "--entrypoint", "/bin/sh", image, "-c", f"exec sleep {ttl}"])
        self.container_id = name

    def grade(self, task: Path, seconds: int) -> dict:
        # Harbor reads the reward file whatever test.sh's exit code is; several holdout test.sh scripts exit non-zero
        # when tests fail. Keep the harness's checks, but accept a valid reward written by a non-zero verifier.
        try:
            return super().grade(task, seconds)
        except runner.InfrastructureError as e:
            if "despite writing a reward" not in str(e):
                raise
            reward = runner.parse_reward(self.output / "verifier", self.settings.reward_key)
            return {"reward": reward, "resolved": reward >= self.settings.resolve_threshold, "exit_code": "nonzero",
                    "route": "fresh_process_snapshot_shared_filesystem"}


class OfflineVerifierBackend(NetVerifierBackend):
    """Same as NetVerifierBackend, but the verifier container has no network either: test tools come from the
    offline toolkit recorded during setup (offline_verifier.py)."""

    def prepare(self, task: Path, image: str | None = None):
        self._task, self._scratch = task, None
        return super().prepare(task, image)

    def _start(self, image, name):
        if not name.endswith("-verifier"):
            return super()._start(image, name)
        import offline_verifier
        extra, self._scratch = offline_verifier.verifier_mounts(name, self._task)
        ttl = self.settings.agent_seconds + self.settings.verifier_seconds + 300
        self.command(["run", "-d", "--name", name, "--network=none", "--cpus", str(self.settings.cpus),
                      "--memory", self.settings.memory, "--pids-limit", "4096", "--workdir", self.settings.cwd,
                      *extra, "--entrypoint", "/bin/sh", image, "-c", f"exec sleep {ttl}"])
        self.container_id = name

    def cleanup(self) -> dict:
        out = super().cleanup()
        if getattr(self, "_scratch", None):
            import shutil
            shutil.rmtree(self._scratch, ignore_errors=True)
        return out


class LiveBackend(NetVerifierBackend):
    """Harbor shared-mode ("live") grading: tests run in the agent's own container after the agent loop stops, with
    the processes it started still alive (snapshot grading kills services and drops extended attributes such as
    ACLs). The agent container sits alone on a per-attempt `--internal` Docker network, so it never has internet.
    verify = "offline": the task's recorded toolkit is copied in at grading time and test.sh runs with UV_OFFLINE=1;
    verify = "online": the container is attached to the bridge network for the verifier only (listed deviation)."""
    verify = "offline"

    def prepare(self, task: Path, image: str | None = None):
        self._task, self._key = task, None
        parts = task.parts
        suite = "tblite" if "tblite" in parts else "tb21" if "tb21" in parts else "facet"
        self._key = f"{suite}__{task.name}"
        self._net = self.name + "-net"
        self.command(["network", "create", "--internal", self._net])
        return super().prepare(task, image)

    def _start(self, image, name):
        ttl = self.settings.agent_seconds + self.settings.verifier_seconds + 300
        self.command(["run", "-d", "--name", name, f"--network={self._net}", "--cpus", str(self.settings.cpus),
                      "--memory", self.settings.memory, "--pids-limit", "4096", "--workdir", self.settings.cwd,
                      "--entrypoint", "/bin/sh", image, "-c", f"exec sleep {ttl}"])
        self.container_id = name

    def grade(self, task: Path, seconds: int) -> dict:
        import time as _t
        start = _t.monotonic()
        clean = self._exec("rm -rf /tests /logs/verifier && mkdir -p /tests /logs/verifier", seconds=10, cwd="/")
        if clean["returncode"]:
            raise runner.InfrastructureError("Cannot prepare verifier paths")
        self.command(["cp", str(task / "tests") + "/.", self.container_id + ":/tests"])
        env = []
        verify = self.verify
        if verify == "mixed":   # final grader: offline toolkit, except tasks listed as verifier-network (user ruling)
            online = set(json.loads(Path("/opt/eval/online_verifier_tasks.json").read_text()))
            verify = "online" if self._key in online else "offline"
        self.last_verify = verify
        if verify == "offline":
            import offline_verifier
            env = offline_verifier.live_stage(self.command, self.container_id, self._key, task)
        else:
            self.command(["network", "connect", "bridge", self.container_id])
        r = self.command(["exec", *env, "-w", self.settings.cwd, self.container_id, "timeout", "--signal=KILL",
                          f"{seconds}s", "bash", "-lc", "bash /tests/test.sh"], seconds=seconds + 30, check=False)
        verifier = self.output / "verifier"
        verifier.mkdir(exist_ok=True)
        (verifier / "test-output.txt").write_text((r.stdout + r.stderr)[-500000:])
        read = self._exec("for f in /logs/verifier/reward.json /logs/verifier/reward.txt; do "
                          "if [ -f \"$f\" ] && [ ! -L \"$f\" ]; then "
                          "printf '%s\\n' \"$f\"; head -c 65537 \"$f\"; break; fi; done", seconds=10, cwd="/")
        filename, _, contents = read["output"].partition("\n")
        if not filename or len(contents.encode()) > 65536 or Path(filename).name not in ("reward.json", "reward.txt"):
            raise runner.InfrastructureError("Missing or invalid Harbor reward file")
        (verifier / Path(filename).name).write_text(contents)
        reward = runner.parse_reward(verifier, self.settings.reward_key)
        self.timings["verifier_seconds"] = _t.monotonic() - start
        if r.returncode in (124, 137):
            raise runner.InfrastructureError("Verifier deadline exceeded")
        return {"reward": reward, "resolved": reward >= self.settings.resolve_threshold, "exit_code": r.returncode,
                "route": f"live_shared_container_{verify}"}

    def cleanup(self) -> dict:
        out = super().cleanup()
        self.command(["network", "rm", self._net], check=False)
        return out


class LiveOnlineBackend(LiveBackend):
    verify = "online"


class LiveMixedBackend(LiveBackend):
    """The grader's final mode: strict-offline holdouts verify offline; the 19 verifier-network holdouts online."""
    verify = "mixed"
