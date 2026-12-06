import builtins
from decimal import Inexact, localcontext
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from simulator import FOLDERS, TOOLS, ToyTools, encoded, validate_seed
from generate_tasks import oracle_call, task_spec

ROOT = Path(__file__).resolve().parent


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.engine = ToyTools(7)

    def test_arithmetic_and_rounding(self):
        cases = [("add", "0.1", "0.2", "0.3"), ("subtract", "1", "1", "0"),
                 ("multiply", "-3.5", "2", "-7"), ("divide", "1", "3", "0.333333333333"),
                 ("multiply", "0.000001", "0.000001", "0.000000000001"),
                 ("divide", "1", "8192", "0.000122070312"),
                 ("divide", "3", "8192", "0.000366210938")]
        for operation, left, right, expected in cases:
            with self.subTest(operation=operation, left=left):
                self.assertEqual(self.engine.execute(TOOLS[0], {"operation": operation, "left": left, "right": right}),
                                 {"ok": True, "result": {"decimal": expected}})

    def test_ambient_decimal_context_does_not_change_tool_outputs(self):
        arguments = {"operation": "multiply", "left": "999999999.123456", "right": "999999999.123456"}
        baseline = self.engine.execute(TOOLS[0], arguments)
        with localcontext() as context:
            context.prec = 2
            context.traps[Inexact] = True
            self.assertEqual(self.engine.execute(TOOLS[0], arguments), baseline)
            self.assertEqual(self.engine.execute(TOOLS[0], {"operation": "divide", "left": "1", "right": "3"}),
                             {"ok": True, "result": {"decimal": "0.333333333333"}})

    def test_decimal_grammar_rejects_nonfinite_exponents_code_and_numbers(self):
        for value in ("NaN", "Infinity", "1e3", "01", "+1", "1.0000001", "1000000000", "__import__('os')", 1, True, None, []):
            with self.subTest(value=value):
                self.assertEqual(self.engine.execute(TOOLS[0], {"operation": "add", "left": value, "right": "1"})["error"]["code"],
                                 "invalid_decimal")

    def test_division_by_zero_and_unknown_operation(self):
        self.assertEqual(self.engine.execute(TOOLS[0], {"operation": "divide", "left": "1", "right": "-0"})["error"]["code"], "division_by_zero")
        self.assertEqual(self.engine.execute(TOOLS[0], {"operation": "power", "left": "1", "right": "2"})["error"]["code"], "invalid_operation")

    def test_unit_conversions_and_dimension_rejection(self):
        self.assertEqual(self.engine.execute(TOOLS[1], {"quantity": "2.5", "from_unit": "h", "to_unit": "s"}),
                         {"ok": True, "result": {"quantity": "9000", "unit": "s", "dimension": "duration"}})
        self.assertEqual(self.engine.execute(TOOLS[1], {"quantity": "2.5", "from_unit": "kg", "to_unit": "m"})["error"]["code"], "dimension_mismatch")
        self.assertEqual(self.engine.execute(TOOLS[1], {"quantity": "1", "from_unit": "C", "to_unit": "F"})["error"]["code"], "invalid_unit")

    def test_gregorian_leap_days_and_weekdays(self):
        self.assertEqual(self.engine.execute(TOOLS[2], {"date": "2024-02-28", "days": 1}),
                         {"ok": True, "result": {"date": "2024-02-29", "weekday": "Thursday"}})
        self.assertEqual(self.engine.execute(TOOLS[2], {"date": "2100-02-28", "days": 1})["result"]["date"], "2100-03-01")

    def test_date_invalid_types_and_calendar_boundaries(self):
        for arguments in ({"date": "2023-02-29", "days": 1}, {"date": "0001-01-01", "days": -1},
                          {"date": "2024-02-28", "days": True}, {"date": "2024-02-28", "days": 3651},
                          {"date": "2024-2-28", "days": 1}):
            self.assertFalse(self.engine.execute(TOOLS[2], arguments)["ok"])

    def test_catalog_is_seeded_immutable_and_not_host_filesystem(self):
        before = self.engine.execute(TOOLS[3], {"folder": FOLDERS[0]})
        self.assertEqual(before, ToyTools(7).execute(TOOLS[3], {"folder": FOLDERS[0]}))
        self.assertNotEqual(before, ToyTools(8).execute(TOOLS[3], {"folder": FOLDERS[0]}))
        before["result"]["entries"][0]["entry_name"] = "changed"
        with patch.object(builtins, "open", side_effect=AssertionError("host file access")):
            fresh = self.engine.execute(TOOLS[3], {"folder": FOLDERS[0]})
            self.assertNotEqual(fresh["result"]["entries"][0]["entry_name"], "changed")
            for path in ("/etc/passwd", "../../", "/toy/archive/../notes", "/toy/archive/", "."):
                self.assertEqual(self.engine.execute(TOOLS[3], {"folder": path})["error"]["code"], "unknown_toy_folder")

    def test_strict_argument_fields_all_tools(self):
        for index in range(4):
            call = oracle_call(task_spec(3, index))
            for arguments in ({}, {**call["arguments"], "extra": 1}, [], None):
                self.assertEqual(self.engine.execute(call["tool"], arguments)["error"]["code"], "invalid_arguments")

    def test_request_id_and_unknown_tool(self):
        valid = {"request_id": "a-1", "tool": TOOLS[3], "arguments": {"folder": FOLDERS[0]}}
        self.assertTrue(self.engine.respond(valid)["ok"])
        self.assertEqual(self.engine.respond({**valid, "request_id": "bad\nline"})["error"]["code"], "invalid_request_id")
        self.assertEqual(self.engine.respond({**valid, "extra": 1})["error"]["code"], "invalid_arguments")
        self.assertEqual(self.engine.respond({**valid, "tool": []})["error"]["code"], "unknown_tool")

    def test_seed_rejects_ambiguity(self):
        for seed in (-1, True, "1", 1.0, 2**63):
            with self.assertRaises(ValueError):
                validate_seed(seed)


class TaskAndCliTests(unittest.TestCase):
    def test_structured_tasks_are_reproducible_and_have_no_replies(self):
        baseline = [task_spec(42, index) for index in range(128)]
        self.assertEqual(baseline, [task_spec(42, index) for index in range(128)])
        self.assertNotEqual(baseline, [task_spec(43, index) for index in range(128)])
        self.assertEqual(len({row["task_id"] for row in baseline}), 128)
        self.assertEqual({row["required_tool"] for row in baseline}, set(TOOLS))
        for row in baseline:
            self.assertFalse(row["contains_assistant_reply"])
            self.assertEqual(row["leak_check_status"], "pending_opus")
            self.assertNotIn("messages", row)
            self.assertNotIn("answer", row)
            self.assertTrue(ToyTools(42).respond(oracle_call(row))["ok"])

    def test_task_generation_independent_of_decimal_context(self):
        baseline = [task_spec(42, index) for index in range(16)]
        with localcontext() as context:
            context.prec = 2
            self.assertEqual(baseline, [task_spec(42, index) for index in range(16)])

    def test_task_slicing_matches_whole_inventory(self):
        whole = [task_spec(99, index) for index in range(32)]
        chunks = [task_spec(99, index) for start in range(0, 32, 8) for index in range(start, start + 8)]
        self.assertEqual(whole, chunks)
        for index in (-1, True, 1_000_000):
            with self.assertRaises(ValueError):
                task_spec(0, index)

    def test_jsonl_cli_rejects_invalid_input_and_recovers(self):
        valid = encoded(oracle_call(task_spec(0, 0))).encode()
        payload = b'{"x":NaN}\n{"request_id":"a","request_id":"b"}\n' + b'x' * 65537 + b'\n' + valid + b'\n'
        run = subprocess.run([sys.executable, str(ROOT / "simulator.py"), "--seed", "0"], input=payload,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, check=True)
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertEqual([row["error"]["code"] for row in rows[:3]], ["invalid_json", "invalid_json", "request_too_large"])
        self.assertTrue(rows[-1]["ok"])
        self.assertEqual(run.stderr, b"")

    def test_generator_cli_and_published_registry(self):
        run = subprocess.run([sys.executable, str(ROOT / "generate_tasks.py"), "--seed", "5", "--count", "8"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, check=True)
        self.assertEqual([json.loads(line) for line in run.stdout.splitlines()], [task_spec(5, i) for i in range(8)])
        registry = json.loads((ROOT / "tool_schemas.json").read_text())
        self.assertEqual(tuple(item["name"] for item in registry["tools"]), TOOLS)
        for i, item in enumerate(registry["tools"]):
            self.assertFalse(item["parameters"]["additionalProperties"])
            self.assertEqual(set(oracle_call(task_spec(5, i))["arguments"]), set(item["parameters"]["required"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
