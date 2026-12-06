"""A deterministic, in-memory public toy tool environment; Python stdlib only.

Tool execution never reads the host filesystem, executes code, or uses a network.
The command-line interface accepts and emits one JSON object per line.
"""
from __future__ import annotations

import argparse
import datetime as dt
from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import re
import sys

VERSION = "musesae.public_toy_tools/v1"
TOOLS = ("public_decimal_operation", "public_unit_scale", "public_calendar_shift", "public_catalog_list")
FOLDERS = ("/toy/archive", "/toy/notes", "/toy/tables")
MAX_REQUEST_BYTES = 65536
DECIMAL_PATTERN = r"-?(?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,6})?"
_NUMBER = re.compile(DECIMAL_PATTERN + r"\Z")
_UNITS = {
    "m": ("length", Decimal("1")), "cm": ("length", Decimal("0.01")),
    "km": ("length", Decimal("1000")), "g": ("mass", Decimal("1")),
    "kg": ("mass", Decimal("1000")), "s": ("duration", Decimal("1")),
    "min": ("duration", Decimal("60")), "h": ("duration", Decimal("3600")),
}
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


class ToolError(ValueError):
    def __init__(self, code: str, message: str):
        self.code, self.message = code, message
        super().__init__(message)


def validate_seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ToolError("invalid_seed", "Seed must be an integer from 0 through 2^63-1.")
    return seed


def draw(seed: int, index: int, domain: str) -> int:
    """Platform-independent deterministic choices, independent of process RNG."""
    validate_seed(seed)
    if type(index) is not int or index < 0 or not isinstance(domain, str):
        raise ToolError("invalid_index", "Sequence index must be a nonnegative integer.")
    raw = f"{VERSION}|{seed}|{index}|{domain}".encode("ascii")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def decimal_input(value: object) -> Decimal:
    if not isinstance(value, str) or _NUMBER.fullmatch(value) is None:
        raise ToolError("invalid_decimal", "Decimal arguments must use the bounded decimal-string grammar.")
    return Decimal(value)


def decimal_output(value: Decimal) -> str:
    # Twelve fractional places are sufficient for this deliberately simple tool.
    # Round the whole result once and preserve neither exponent notation nor -0.
    with localcontext(Context(prec=60, rounding=ROUND_HALF_EVEN)):
        value = value.quantize(Decimal("0.000000000001"))
    if value == 0:
        return "0"
    rendered = format(value, "f")
    return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered


def exact_keys(arguments: object, keys: tuple[str, ...]) -> dict:
    if not isinstance(arguments, dict) or set(arguments) != set(keys):
        raise ToolError("invalid_arguments", "Arguments must contain exactly the documented fields.")
    return arguments


class ToyTools:
    def __init__(self, seed: int = 0):
        self.seed = validate_seed(seed)
        # In-memory catalog only. No input path is ever passed to an OS API.
        self._catalog = {
            folder: tuple((f"toy_record_{index:02d}.{extension}",
                           32 + draw(seed, index, f"catalog:{folder}") % 8192)
                          for index, extension in enumerate(("txt", "csv", "json")))
            for folder in FOLDERS
        }

    def _execute(self, name: str, arguments: object) -> dict:
        if name == "public_decimal_operation":
            a = exact_keys(arguments, ("operation", "left", "right"))
            operation = a["operation"]
            if not isinstance(operation, str) or operation not in ("add", "subtract", "multiply", "divide"):
                raise ToolError("invalid_operation", "Operation must be add, subtract, multiply, or divide.")
            left, right = decimal_input(a["left"]), decimal_input(a["right"])
            with localcontext(Context(prec=60, rounding=ROUND_HALF_EVEN)):
                if operation == "add":
                    result = left + right
                elif operation == "subtract":
                    result = left - right
                elif operation == "multiply":
                    result = left * right
                else:
                    if right == 0:
                        raise ToolError("division_by_zero", "Divisor must be nonzero.")
                    result = left / right
            return {"decimal": decimal_output(result)}
        if name == "public_unit_scale":
            a = exact_keys(arguments, ("quantity", "from_unit", "to_unit"))
            if any(not isinstance(a[key], str) or a[key] not in _UNITS for key in ("from_unit", "to_unit")):
                raise ToolError("invalid_unit", "Unit is not in the published unit list.")
            source, target = _UNITS[a["from_unit"]], _UNITS[a["to_unit"]]
            if source[0] != target[0]:
                raise ToolError("dimension_mismatch", "Source and destination units must have the same dimension.")
            with localcontext(Context(prec=60, rounding=ROUND_HALF_EVEN)):
                result = decimal_input(a["quantity"]) * source[1] / target[1]
            return {"quantity": decimal_output(result), "unit": a["to_unit"], "dimension": source[0]}
        if name == "public_calendar_shift":
            a = exact_keys(arguments, ("date", "days"))
            if (not isinstance(a["date"], str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", a["date"]) is None
                    or type(a["days"]) is not int or not -3650 <= a["days"] <= 3650):
                raise ToolError("invalid_date_arguments", "Use an ISO calendar date and an integer day offset within 3650 days.")
            try:
                result = dt.date.fromisoformat(a["date"]) + dt.timedelta(days=a["days"])
            except (ValueError, OverflowError):
                raise ToolError("date_out_of_range", "Input or result is outside the supported Gregorian calendar.") from None
            return {"date": result.isoformat(), "weekday": _WEEKDAYS[result.weekday()]}
        if name == "public_catalog_list":
            a = exact_keys(arguments, ("folder",))
            if not isinstance(a["folder"], str) or a["folder"] not in self._catalog:
                raise ToolError("unknown_toy_folder", "Folder must equal one of the three published toy catalog paths.")
            return {"folder": a["folder"], "entries": [
                {"entry_name": name, "entry_kind": "file", "size_bytes": size}
                for name, size in self._catalog[a["folder"]]]}
        raise ToolError("unknown_tool", "Tool name is not in the public tool registry.")

    def execute(self, name: object, arguments: object) -> dict:
        try:
            if not isinstance(name, str):
                raise ToolError("unknown_tool", "Tool name must be a string in the public registry.")
            result = self._execute(name, arguments)
            return {"ok": True, "result": result}
        except ToolError as error:
            return {"ok": False, "error": {"code": error.code, "message": error.message}}
        except (InvalidOperation, OverflowError):
            return {"ok": False, "error": {"code": "numeric_range", "message": "Result exceeds the documented numeric range."}}

    def respond(self, request: object) -> dict:
        try:
            r = exact_keys(request, ("request_id", "tool", "arguments"))
            if not isinstance(r["request_id"], str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", r["request_id"]) is None:
                raise ToolError("invalid_request_id", "Request ID must be 1-64 ASCII letters, digits, dots, underscores, or hyphens.")
        except ToolError as error:
            return {"schema": VERSION, "request_id": None, "ok": False,
                    "error": {"code": error.code, "message": error.message}}
        return {"schema": VERSION, "request_id": r["request_id"], **self.execute(r["tool"], r["arguments"])}


def encoded(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        engine = ToyTools(args.seed)
    except ToolError as error:
        parser.error(error.message)
    while True:
        raw = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 2)
        if not raw:
            return 0
        if len(raw) > MAX_REQUEST_BYTES:
            while raw and not raw.endswith(b"\n"):
                raw = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 2)
            result = {"schema": VERSION, "request_id": None, "ok": False,
                      "error": {"code": "request_too_large", "message": "JSON request exceeds 65536 bytes."}}
        else:
            try:
                request = json.loads(raw, object_pairs_hook=unique_object,
                                     parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                result = engine.respond(request)
            except (ValueError, UnicodeError, RecursionError):
                result = {"schema": VERSION, "request_id": None, "ok": False,
                          "error": {"code": "invalid_json", "message": "Request must be one finite JSON object."}}
        print(encoded(result), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
