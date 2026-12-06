"""CPU contract checks using the real upstream agent and an HTTP fixture model.

These checks do not claim real model quality or Docker/Daytona throughput.
"""
import dataclasses
import http.server
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ["MSWEA_SILENT_STARTUP"] = "1"
os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "1"

from shared_harness.runner import (AgentDeadline, DockerBackend, InfrastructureError, Settings,
                                   freeze_plan, hard_deadline, make_model, parse_reward, run_attempt, service_failure, summarize)

IDENTITY = {"repository": "fixture/open-model", "revision": "0" * 40, "pin_sha256": "1" * 64,
            "served_model": "fixture-model", "hardware": "CPU_HTTP_FIXTURE_NOT_A_BENCHMARK"}


class FixtureBackend:
    """Own tiny local fixture only; never usable as an untrusted task executor."""
    def __init__(self, settings, output, attempt_id):
        self.output, self.settings = output, settings
        self.timings, self.events = {}, []
        self.image_id = "fixture:no-docker"
        self.work = output / "fixture-work"

    def prepare(self, task, image=None):
        self.work.mkdir()

    def execute(self, action):
        from minisweagent.exceptions import Submitted
        command = action["command"]
        if command == "write correct fixture answer":
            (self.work / "answer.txt").write_text("42")
        elif command == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            raise Submitted({"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}})
        else:
            return {"output": "unsupported fixture command", "returncode": 1, "exception_info": ""}
        return {"output": "", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return {"system": "Linux", "release": "fixture", "version": "fixture", "machine": "x86_64"}

    def serialize(self):
        return {"info": {"fixture_only": True}}

    def grade(self, task, seconds):
        verifier = self.output / "verifier"
        verifier.mkdir()
        subprocess.run(["bash", str(task / "tests/test.sh")], check=True, timeout=seconds,
                       env={**os.environ, "FIXTURE_WORK": str(self.work), "FIXTURE_REWARD": str(verifier)})
        reward = parse_reward(verifier)
        return {"reward": reward, "resolved": reward == 1, "route": "CPU_fixture_tests"}

    def cleanup(self):
        return {"confirmed": True, "reason": "no containers; fixture only"}


def deterministic_model(identity, settings, seed, secrets, events):
    from minisweagent.models.test_models import DeterministicModel, make_output
    commands = ["write correct fixture answer"] if seed == 1 else []
    commands += ["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
    return DeterministicModel(outputs=[make_output("CPU fixture", [{"command": command}]) for command in commands])


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.task = self.root / "fixture"
        (self.task / "environment").mkdir(parents=True)
        (self.task / "tests").mkdir()
        (self.task / "task.toml").write_text("[agent]\ntimeout_sec=10\n[verifier]\ntimeout_sec=10\n")
        (self.task / "environment/Dockerfile").write_text("FROM fixture:preloaded\n")
        (self.task / "instruction.md").write_text("Write the correct fixture answer.")
        (self.task / "tests/test.sh").write_text(
            'set -eu\nreward=0\nif [ "$(cat "$FIXTURE_WORK/answer.txt" 2>/dev/null || true)" = 42 ]; '
            'then reward=1; fi\nprintf "{\\\"reward\\\":%s}\\n" "$reward" > "$FIXTURE_REWARD/reward.json"\n')
        self.manifest = {"model": IDENTITY, "seeds": [0, 1],
                         "tasks": [{"task_id": "fixture", "path": str(self.task)}]}
        self.settings, self.plan = freeze_plan(self.manifest)

    def tearDown(self):
        self.temp.cleanup()

    def test_actual_upstream_agent_start_fails_solution_passes(self):
        results = [run_attempt(plan, self.settings, IDENTITY, self.root / plan["attempt_id"],
                               model_factory=deterministic_model, backend_factory=FixtureBackend, check_endpoint=False)
                   for plan in self.plan]
        self.assertEqual([result["category"] for result in results], ["unresolved", "resolved"])
        self.assertEqual([result["reward"] for result in results], [0.0, 1.0])
        self.assertTrue(all(result["cleanup"]["confirmed"] for result in results))
        trajectory = json.loads((self.root / self.plan[1]["attempt_id"] / "trajectory.json").read_text())
        self.assertEqual(trajectory["info"]["mini_version"], "2.4.6")
        self.assertEqual(trajectory["info"]["model_stats"]["api_calls"], 2)
        self.assertEqual(summarize(self.plan, results, 10)["resolve_rate_fixed_denominator"], 0.5)
        import jsonschema
        schema = json.loads((Path(__file__).parent.parent / "result.schema.json").read_text())
        for result in results:
            jsonschema.validate(result, schema)

    def test_missing_invalid_and_model_failure_keep_denominator(self):
        summary = summarize(self.plan, [{"attempt_id": self.plan[0]["attempt_id"], "category": "resolved", "resolved": True}], 10)
        self.assertEqual(summary["planned_attempts"], 2)
        self.assertEqual(summary["resolve_rate_fixed_denominator"], 0.5)
        self.assertFalse(summary["score_ready"])
        self.assertEqual(summary["categories"]["missing_result"], 1)
        (self.task / "tests/test.sh").unlink()
        result = run_attempt(self.plan[0], self.settings, IDENTITY, self.root / "invalid",
                             model_factory=deterministic_model, backend_factory=FixtureBackend, check_endpoint=False)
        self.assertEqual(result["category"], "invalid_task")
        self.assertTrue(result["cleanup"]["confirmed"])

    def test_frozen_task_mutation_is_rejected(self):
        (self.task / "instruction.md").write_text("changed")
        result = run_attempt(self.plan[0], self.settings, IDENTITY, self.root / "changed",
                             model_factory=deterministic_model, backend_factory=FixtureBackend, check_endpoint=False)
        self.assertEqual(result["category"], "invalid_task")

    def test_bad_rewards_are_not_fail_scores(self):
        folder = self.root / "rewards"
        folder.mkdir()
        for payload in ('{"reward":NaN}', '{"reward":true}', '{"reward":2}', '{"reward":"1"}', '{}', 'null'):
            (folder / "reward.json").write_text(payload)
            with self.assertRaises(InfrastructureError):
                parse_reward(folder)

    def test_unconfirmed_cleanup_invalidates_headline(self):
        class LeakingFixture(FixtureBackend):
            def cleanup(self):
                return {"confirmed": False}
        result = run_attempt(self.plan[1], self.settings, IDENTITY, self.root / "leaking",
                             model_factory=deterministic_model, backend_factory=LeakingFixture, check_endpoint=False)
        self.assertEqual(result["category"], "cleanup_failure")
        self.assertEqual(result["category_before_cleanup"], "resolved")
        self.assertFalse(summarize([self.plan[1]], [result], 1)["score_ready"])

    def test_hard_deadline_interrupts_blocking_query(self):
        started = time.monotonic()
        with self.assertRaises(AgentDeadline):
            with hard_deadline(0.05):
                time.sleep(5)
        self.assertLess(time.monotonic() - started, 1)

    def test_hard_deadline_is_not_swallowed_by_upstream_retry(self):
        model = make_model(IDENTITY, self.settings, 1, ("http://unused/v1", "fixture-key"), [])
        started = time.monotonic()
        with patch.dict(os.environ, {"MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "10"}):
            with patch("litellm.completion", side_effect=lambda **kwargs: time.sleep(5)) as completion:
                with self.assertRaises(AgentDeadline):
                    with hard_deadline(0.05):
                        model.query([{"role": "user", "content": "fixture"}])
                self.assertEqual(completion.call_count, 1)
        self.assertLess(time.monotonic() - started, 1)

    def test_task_mutation_during_rollout_invalidates_grading(self):
        task = self.task
        class MutatingFixture(FixtureBackend):
            def execute(self, action):
                (task / "tests/test.sh").write_text("changed after plan")
                return super().execute(action)
        result = run_attempt(self.plan[1], self.settings, IDENTITY, self.root / "mutated-inflight",
                             model_factory=deterministic_model, backend_factory=MutatingFixture, check_endpoint=False)
        self.assertEqual(result["category"], "invalid_task")
        self.assertEqual(result["failure_phase"], "verifier")

    def test_service_failure_is_separate_from_model_content_failure(self):
        for code in (429, 500, 502, 503, 504):
            error = RuntimeError("fixture HTTP failure")
            error.status_code = code
            self.assertTrue(service_failure(error))
        self.assertTrue(service_failure(ConnectionError("fixture unavailable")))
        self.assertTrue(service_failure(TimeoutError("fixture timeout")))
        self.assertFalse(service_failure(ValueError("fixture bad model output")))
        def failed_model(identity, settings, seed, secrets, events):
            from minisweagent.models.test_models import DeterministicModel, make_output
            return DeterministicModel(outputs=[make_output("failure", [{"raise": ConnectionError("fixture")}])])
        result = run_attempt(self.plan[0], self.settings, IDENTITY, self.root / "service-failure",
                             model_factory=failed_model, backend_factory=FixtureBackend, check_endpoint=False)
        self.assertEqual(result["category"], "infrastructure_failure")
        self.assertEqual(result["failure_phase"], "agent")
        self.assertTrue(result["cleanup"]["confirmed"])

    def test_reply_caps_default_by_model_and_reject_over_cap(self):
        manifest = {**self.manifest, "model": {**IDENTITY, "repository": "Qwen/Qwen3.8-27B"}}
        settings, _ = freeze_plan(manifest)
        self.assertEqual(settings.max_tokens, 31908)
        self.assertEqual(self.settings.max_tokens, 20480)
        manifest["settings"] = {"max_tokens": 31909}
        with self.assertRaises(ValueError):
            freeze_plan(manifest)

    def test_http_model_real_tool_parse_seed_headers_and_redaction(self):
        requests_seen = []
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, obj):
                encoded = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self):
                self.reply({"data": [{"id": "fixture-model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests_seen.append({"body": body, "key": self.headers.get("Authorization"),
                                      "preview": self.headers.get("x-daytona-preview-token")})
                command = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" if len(requests_seen) > 1 else "write correct fixture answer"
                self.reply({"id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture-model",
                            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                                "role": "assistant", "content": "fixture", "tool_calls": [{"id": "call_1", "type": "function",
                                "function": {"name": "bash", "arguments": json.dumps({"command": command})}}]}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        settings = dataclasses.replace(self.settings, max_tokens=512, request_seconds=5)
        try:
            with patch.dict(os.environ, {"ROLLOUT_API_BASE": f"http://127.0.0.1:{server.server_port}/v1",
                                         "ROLLOUT_API_KEY": "fixture-secret-key",
                                         "ROLLOUT_API_HEADERS_JSON": '{"x-daytona-preview-token":"fixture-preview-secret"}'}):
                result = run_attempt(self.plan[1], settings, IDENTITY, self.root / "http",
                                     backend_factory=FixtureBackend)
            self.assertEqual(result["category"], "resolved", result)
            self.assertEqual(len(requests_seen), 2)
            self.assertEqual(requests_seen[0]["body"]["seed"], 1)
            self.assertEqual(requests_seen[0]["body"]["max_tokens"], 512)
            self.assertEqual(requests_seen[0]["key"], "Bearer fixture-secret-key")
            self.assertEqual(requests_seen[0]["preview"], "fixture-preview-secret")
            for path in (self.root / "http").rglob("*.json"):
                text = path.read_text()
                self.assertNotIn("fixture-secret-key", text)
                self.assertNotIn("fixture-preview-secret", text)
            events = json.loads((self.root / "http/events.json").read_text())
            self.assertEqual(events[0]["usage"]["completion_tokens"], 5)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
