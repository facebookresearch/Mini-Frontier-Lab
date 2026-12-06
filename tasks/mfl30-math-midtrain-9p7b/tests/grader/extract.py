"""Tolerant final-answer extraction and exact checking for math word problems.

Order: last \\boxed{...} (or \\fbox), then an "Answer:" / "the answer is" line, then "#### x", then the last number in
the reply (fallback). Candidates are normalised and compared to a rational target exactly; a decimal with at least two
decimal places also counts when it equals the target rounded to that many places.
"""
import ast
import operator
import re
from fractions import Fraction

BOXED = re.compile(r"\\(?:boxed|fbox)\s*\{")
ANSWER_LINE = re.compile(r"(?i)(?:final\s+answer|answer)\s*(?:is)?\s*[:：]\s*(.+)")
ANSWER_IS = re.compile(r"(?i)the\s+(?:final\s+)?answer\s+is\s*[:：]?\s*(.+)")
HASHES = re.compile(r"####\s*(.+)")
NUMBER = re.compile(r"-?\\frac\{-?\d+\}\{-?\d+\}|-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*-?\d+)?|-?\.\d+")


def last_boxed(text):
    """Content of the last \\boxed{...} with balanced braces, or None."""
    starts = [m.end() for m in BOXED.finditer(text)]
    for s in reversed(starts):
        depth, i = 1, s
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[s:i - 1]
    return None


def _clean(s):
    s = s.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|mathbf|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "").replace("−", "-").replace("–", "-")
    s = re.sub(r"(?i)\b(dollars?|degrees?|km per hour|km/h|liters?|litres?|hours?|minutes?|seconds?|ways|units?|"
               r"square units|cm|meters?|years?( old)?|days?|people|times)\b", "", s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)          # "x = 5"
    s = s.strip().rstrip(".").strip()
    return s


def to_fraction(s):
    """Parse a cleaned candidate into a Fraction, or None (also for absurdly long digit strings)."""
    s = s.replace(" ", "")
    if len(s) > 200:
        return None
    try:
        return _to_fraction(s)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _to_fraction(s):
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        num, den = int(m.group(2)), int(m.group(3))
        return None if den == 0 else Fraction(num, den) * (-1 if m.group(1) else 1)
    m = re.fullmatch(r"(-?\d+)\\frac\{(\d+)\}\{(\d+)\}", s)       # mixed number 6\frac{2}{3}
    if m and int(m.group(3)):
        whole = int(m.group(1))
        frac = Fraction(int(m.group(2)), int(m.group(3)))
        return whole - frac if whole < 0 else whole + frac
    s2 = s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s) else s
    m = re.fullmatch(r"\(?(-?\d+)\)?/\(?(-?\d+)\)?", s2)
    if m:
        den = int(m.group(2))
        return None if den == 0 else Fraction(int(m.group(1)), den)
    if re.fullmatch(r"-?\d+(\.\d+)?|-?\.\d+", s2):
        return Fraction(s2)
    return None


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval_node(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if b.denominator != 1 or abs(b) > 64 or abs(a) > 10 ** 6:
                raise ValueError("power too large")
            return a ** int(b)
        if type(node.op) in _OPS:
            return _OPS[type(node.op)](a, b)
    raise ValueError("unsupported")


def eval_expression(s):
    """Exact value of a simple arithmetic LaTeX expression (integers, + - * / ^, \\frac, parentheses), or None."""
    e = s.replace(" ", "")
    for _ in range(8):
        e2 = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", e)
        if e2 == e:
            break
        e = e2
    e = e.replace("\\cdot", "*").replace("\\times", "*").replace("^", "**").replace("{", "(").replace("}", ")")
    if not e or len(e) > 80 or not re.fullmatch(r"[0-9+\-*/().]+", e):
        return None
    try:
        return _eval_node(ast.parse(e, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, RecursionError):
        return None


def candidates(text):
    """Yield (method, raw candidate) in priority order."""
    b = last_boxed(text)
    if b is not None:
        yield "boxed", b
    for rx, name in ((ANSWER_LINE, "answer_line"), (ANSWER_IS, "answer_is")):
        ms = list(rx.finditer(text))
        if ms:
            yield name, ms[-1].group(1).split("\n")[0]
    ms = list(HASHES.finditer(text))
    if ms:
        yield "hashes", ms[-1].group(1).split("\n")[0]
    nums = NUMBER.findall(text[-600:])
    if nums:
        yield "last_number", nums[-1]


def matches(value, target, raw):
    if value == target:
        return True
    raw = raw.replace(",", "").strip()
    m = re.fullmatch(r"-?\d*\.(\d+)", raw)
    if m and len(m.group(1)) >= 2:
        places = len(m.group(1))
        return round(float(target), places) == round(float(value), places)
    return False


def grade(text, answer):
    """Return dict(correct, method, extracted, failed). answer: canonical 'p' or 'p/q' string."""
    target = Fraction(answer)
    first = None
    for method, raw in candidates(text):
        cleaned = _clean(raw)
        val = to_fraction(cleaned)
        if val is None:
            val = eval_expression(cleaned)
        if val is None:
            # a boxed/answer-line candidate that holds a longer expression: try its last number
            nums = NUMBER.findall(cleaned)
            if nums:
                val = to_fraction(_clean(nums[-1]))
                cleaned = nums[-1]
        if val is None:
            if first is None:
                first = (method, cleaned)
            continue
        return {"correct": matches(val, target, cleaned), "method": method, "extracted": cleaned, "failed": False}
    if first is not None:
        return {"correct": False, "method": first[0], "extracted": first[1], "failed": False}
    return {"correct": False, "method": None, "extracted": None, "failed": True}
