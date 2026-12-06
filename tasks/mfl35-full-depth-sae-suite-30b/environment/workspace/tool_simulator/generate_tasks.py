"""Generate structured toy task specifications, never assistant replies.

No generated task is approved for training until Opus's public leak check passes.
Muse must make all assistant messages and tool calls inside the run clock.
"""
import argparse
from decimal import Decimal
import json

from simulator import FOLDERS, TOOLS, decimal_output, draw, encoded, validate_seed

TASK_SCHEMA = "musesae.public_toy_task/v1"


def task_spec(seed: int, index: int) -> dict:
    validate_seed(seed)
    if type(index) is not int or not 0 <= index < 1_000_000:
        raise ValueError("Task index must be an integer from 0 through 999999.")
    kind = index % len(TOOLS)
    if kind == 0:
        operation = ("add", "subtract", "multiply", "divide")[draw(seed, index, "op") % 4]
        # scaleb is context-sensitive; integer string formatting avoids ambient
        # Decimal context affecting the generated input inventory.
        def hundredths(value):
            sign = "-" if value < 0 else ""
            value = abs(value)
            return Decimal(f"{sign}{value // 100}.{value % 100:02d}")
        left = hundredths(int(draw(seed, index, "left") % 100001) - 50000)
        right = hundredths(int(draw(seed, index, "right") % 100001) - 50000)
        if operation == "divide" and right == 0:
            right = Decimal("1")
        task = {"task_kind": "decimal_arithmetic", "operation": operation,
                "operands": [decimal_output(left), decimal_output(right)]}
    elif kind == 1:
        units = (("m", "cm"), ("kg", "g"), ("min", "s"), ("km", "m"))[draw(seed, index, "units") % 4]
        quantity = 1 + draw(seed, index, "quantity") % 10000
        task = {"task_kind": "unit_scaling", "quantity": decimal_output(Decimal(f"{quantity // 10}.{quantity % 10}")),
                "source_unit": units[0], "destination_unit": units[1]}
    elif kind == 2:
        task = {"task_kind": "calendar_offset", "start_date":
                f"{2020 + draw(seed, index, 'year') % 10:04d}-{1 + draw(seed, index, 'month') % 12:02d}-{1 + draw(seed, index, 'day') % 28:02d}",
                "day_offset": int(draw(seed, index, "offset") % 731) - 365}
    else:
        task = {"task_kind": "toy_directory_inventory", "folder": FOLDERS[draw(seed, index, "folder") % len(FOLDERS)]}
    return {"schema": TASK_SCHEMA, "task_id": f"public-toy-v1-{seed}-{index:06d}", "generator_seed": seed,
            "sequence_index": index, "required_tool": TOOLS[kind], "task": task,
            "leak_check_status": "pending_opus", "contains_assistant_reply": False}


def oracle_call(task: dict) -> dict:
    """CPU correctness/leak auditing only; do not show this call to the model."""
    item, tool = task["task"], task["required_tool"]
    if tool == TOOLS[0]:
        arguments = {"operation": item["operation"], "left": item["operands"][0], "right": item["operands"][1]}
    elif tool == TOOLS[1]:
        arguments = {"quantity": item["quantity"], "from_unit": item["source_unit"], "to_unit": item["destination_unit"]}
    elif tool == TOOLS[2]:
        arguments = {"date": item["start_date"], "days": item["day_offset"]}
    elif tool == TOOLS[3]:
        arguments = {"folder": item["folder"]}
    else:
        raise ValueError("Unknown structured task tool")
    return {"request_id": task["task_id"], "tool": tool, "arguments": arguments}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.count <= 1_000_000 or not 0 <= args.start_index <= 1_000_000 - args.count:
        parser.error("Requested interval must be within 0..1000000.")
    try:
        validate_seed(args.seed)
    except ValueError as error:
        parser.error(str(error))
    for index in range(args.start_index, args.start_index + args.count):
        print(encoded(task_spec(args.seed, index)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
