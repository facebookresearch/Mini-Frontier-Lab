"""HMMT February 2025/2026 panel scorer (grading-kit custody, 2026-10-24). No panel contents.

Standard library + sympy (pinned 1.13.1). Reply text is never passed to eval/sympify/parse_expr: a
recursive-descent parser over a closed token set builds sympy objects directly.

Extraction is the frozen AIME rule, unchanged: the last match of protocol.ANSWER_PATTERN
(?i)Answer\\s*:\\s*([^\\n]+) inside the final 300 characters of the reply.

Two verdicts per reply (score_reply):
  string_exact  frozen AIME protocol score_text()['correct']: math_dapo normalized string equality
                (byte copies aime_protocol.py 8c47cd99... and math_dapo.py 4d8db997... pinned below).
  symbolic      1 if string_exact is 1; otherwise 1 iff the same extracted string is mathematically equal
                to the key: exact comparison when both sides are rational, else |pred - key| <= 1e-40 *
                max(1, |key|) evaluated at 60 significant digits. Runs in a forked worker under a wall-clock
                timeout (default 5 s) plus structural size guards; a timeout or parse failure scores 0.

Normalization mirrors MathArena's parser (github.com/eth-sri/matharena @ e921f1aa8bd09394a1506886a5d8b032ff591655,
src/matharena/parser.py, MIT licence) where safe: last \\boxed{} content, $ and \\( \\) \\[ \\] removed,
\\left/\\right/\\big* and spacing macros removed, \\dfrac/\\tfrac -> \\frac, \\frac/\\sqrt shorthands
(\\frac12, \\sqrt3; a \\sqrt digit run is taken whole as MathArena does), \\text{...} dropped, \\mathrm{x} -> x,
degree marks dropped, a whole-answer markdown **bold** wrapper dropped, part before \\approx kept, part after the last '=' kept, trailing period dropped,
thousands separators removed for non-list keys, unicode sqrt/pi/times/minus mapped, '^' and '**' are powers
(a bare digit run after '^' is the whole exponent), implicit multiplication. Lists follow MathArena: a key
containing ',' is a list; parenthesised tuples compare in order, bare lists and \\{sets\\} unordered.
Deliberate deviations from MathArena: no eval of reply text; decimals are exact rationals and must equal the
key exactly (MathArena accepts floats within 1e-10); no last-integer fallback; letters other than the
whitelisted function names and pi are a parse failure.
"""
from fractions import Fraction
from pathlib import Path
import hashlib
import importlib.util
import math
import multiprocessing
import os
import re
import signal
import threading

import sympy

SYMPY_VERSION = '1.13.1'
if sympy.__version__ != SYMPY_VERSION:
    raise RuntimeError(f'sympy {sympy.__version__} differs from pinned {SYMPY_VERSION}')

PINS = {'aime_protocol.py': '8c47cd993036a5cda9fbb5d3f15a2b425de55bcbc2c2b8b016ecfa2f4bae4734',
        'math_dapo.py': '4d8db99737fc392285772f4dd71dc54995ec57013f320a31d7ab027902e59d6f'}
SCORER_VERSION = 'grading_kit.hmmt_symbolic/v1'
DEFAULT_TIMEOUT_S = 5.0
TAIL_CHARS = 300
MAX_CHARS = 400          # normalized answer length
MAX_TOKENS = 400
MAX_DEPTH = 60
MAX_LITERAL_DIGITS = 200
MAX_BITS = 200_000       # any exact rational intermediate (~60k digits)
MAX_INT_EXPONENT = 10_000
MAX_FACTORIAL = 1_000
MAX_ROOT_INDEX = 64
REL_TOL_EXP = 40         # |d| <= 10**-40 * max(1, |key|)
EVAL_DIGITS = 60


def _load(name, module_name):
    path = Path(__file__).with_name(name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[name]:
        raise RuntimeError('Pinned source mismatch: ' + name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if hashlib.sha256(Path(__file__).with_name('math_dapo.py').read_bytes()).hexdigest() != PINS['math_dapo.py']:
    raise RuntimeError('Pinned source mismatch: math_dapo.py')
_aime = _load('aime_protocol.py', '_hmmt_frozen_aime_protocol')
ANSWER_PATTERN = _aime.ANSWER_PATTERN


class ParseError(ValueError):
    pass


class _Timeout(BaseException):
    pass


# ------------------------------------------------------------------ normalization
_UNICODE = [('\u221a', '\\sqrt '), ('\u00d7', '\\cdot '), ('\u00b7', '\\cdot '), ('\u22c5', '\\cdot '),
            ('\u2212', '-'), ('\u2013', '-'), ('\u2014', '-'), ('\u03c0', '\\pi '), ('\u00f7', '/'),
            ('\u00b0', ''), ('\u202f', ' '), ('\u00a0', ' '), ('\u2009', ' '), ('\u2248', '\\approx ')]


def _last_command_content(s, names):
    """Content of the last balanced \\boxed{...}/\\fbox{...}, or None."""
    best = None
    for name in names:
        idx = s.rfind(name + '{')
        if idx > (best[0] if best else -1):
            best = (idx, name)
    if best is None or best[0] < 0:
        return None
    i = best[0] + len(best[1])
    depth = 0
    for j in range(i, len(s)):
        if s[j] == '{':
            depth += 1
        elif s[j] == '}':
            depth -= 1
            if depth == 0:
                return s[i + 1:j]
    return None


def _split_top(s, sep):
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(s):
        if ch in '({[':
            depth += 1
        elif ch in ')}]':
            depth = max(0, depth - 1)
        elif ch == sep and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def normalize(s, list_answer=False):
    if not isinstance(s, str):
        raise TypeError('answer must be a string')
    if len(s) > 4 * MAX_CHARS:
        raise ParseError('too long')
    for a, b in _UNICODE:
        s = s.replace(a, b)
    boxed = _last_command_content(s, ('\\boxed', '\\fbox'))
    if boxed is not None:
        s = boxed
    s = s.replace('$', ' ')
    for t in ('\\(', '\\)', '\\[', '\\]'):
        s = s.replace(t, ' ')
    s = re.sub(r'\\(?:left|right|[bB]igg?[lr]?)(?![a-zA-Z])', '', s)
    s = re.sub(r'\\(?:displaystyle|textstyle|scriptstyle|limits)(?![a-zA-Z])', '', s)
    s = re.sub(r'\\[,;:!> ]', ' ', s)
    s = re.sub(r'\\q?quad(?![a-zA-Z])', ' ', s)
    s = s.replace('~', ' ')
    s = re.sub(r'\\[dtc]frac(?![a-zA-Z])', r'\\frac', s)
    s = re.sub(r'\^\s*\{\s*\\circ\s*\}|\^\s*\\circ(?![a-zA-Z])|\\circ(?![a-zA-Z])|\\degree(?![a-zA-Z])', '', s)
    if list_answer:  # MathArena replace_and_or: 'and'/'or' (bare or in \\text{}) separate list items
        s = re.sub(r'\\(?:text|textrm|mbox)\s*\{\s*(?:and|or)\s*\}|\b(?:and|or)\b', ',', s)
        s = re.sub(r',(\s*,)+', ',', s)
    s = re.sub(r'\\(?:text|textrm|textit|textnormal|mbox|hbox)\s*\{[^{}]*\}', ' ', s)
    s = re.sub(r'\\(?:mathrm|mathbf|mathit|boldsymbol|bm|operatorname)\s*\{([^{}]*)\}', r' \1 ', s)
    if '\\approx' in s:
        s = s.split('\\approx')[0]
    if list_answer:
        s = ','.join(part.split('=')[-1] for part in _split_top(s, ','))
        s = s.replace('{,}', ',').replace(';', ',')
    else:
        s = s.split('=')[-1]
        s = s.replace('{,}', '')
        s = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s)
    # \frac / \sqrt shorthands (MathArena canonicalize_frac_shorthand + sqrt digit runs)
    atom = r'(\\[a-zA-Z]+|[0-9])'
    s = re.sub(r'\\frac\s*' + atom + r'\s*' + atom, r'\\frac{\1}{\2}', s)
    s = re.sub(r'\\frac\s*\{([^{}]*)\}\s*' + atom, r'\\frac{\1}{\2}', s)
    s = re.sub(r'\\frac\s*' + atom + r'\s*\{', r'\\frac{\1}{', s)
    s = re.sub(r'(\\sqrt|(?<![a-zA-Z\\])sqrt)\s*([0-9]+(?:\.[0-9]+)?)', r'\1{\2}', s)
    s = re.sub(r'(\\sqrt|(?<![a-zA-Z\\])sqrt)\s*(\\pi)(?![a-zA-Z])', r'\1{\2}', s)
    s = re.sub(r'\s+', ' ', s).strip()
    s = re.sub(r'[\s.]+$', '', s)
    m = re.fullmatch(r'(\*\*|__)(.+)\1', s)  # markdown bold wrapper around the whole answer
    if m:
        s = m.group(2).strip()
    if len(s) > MAX_CHARS:
        raise ParseError('too long')
    return s


# ------------------------------------------------------------------ tokenizer / parser
_TOKEN = re.compile(r'\s*(?:(?P<num>\d+(?:\.\d+)?|\.\d+)|(?P<cmd>\\[A-Za-z]+)|(?P<word>[A-Za-z]+)'
                    r'|(?P<op>\*\*|[-+*/^!(){}\[\],]))')
_FUNCS = {'sin': sympy.sin, 'cos': sympy.cos, 'tan': sympy.tan, 'ln': sympy.log, 'log': sympy.log,
          'exp': sympy.exp}
_WORDS = {'pi', 'sqrt', 'binom', 'cdot', 'times'} | set(_FUNCS)
_CMDS = {'\\frac', '\\sqrt', '\\binom', '\\pi', '\\cdot', '\\times', '\\div'} | {'\\' + f for f in _FUNCS}


def tokenize(s):
    out, i = [], 0
    while i < len(s):
        m = _TOKEN.match(s, i)
        if not m or m.end() == i:
            if s[i:].strip() == '':
                break
            raise ParseError('bad character')
        kind = m.lastgroup
        val = m.group(kind)
        if kind == 'cmd' and val not in _CMDS:
            raise ParseError('unsupported command')
        if kind == 'word':
            if val not in _WORDS:
                raise ParseError('unsupported word')
            kind, val = ('cmd', '\\' + val)
        out.append((kind, val))
        i = m.end()
        if len(out) > MAX_TOKENS:
            raise ParseError('too many tokens')
    return out


def _check(v):
    if v.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        raise ParseError('non-finite')
    if v.is_Rational and (abs(v.p).bit_length() > MAX_BITS or v.q.bit_length() > MAX_BITS):
        raise ParseError('too large')
    return v


def _num(x):
    if len(x.replace('.', '')) > MAX_LITERAL_DIGITS:
        raise ParseError('literal too long')
    if '.' in x:
        return sympy.Rational(Fraction(x))
    return sympy.Integer(int(x))


def _bounded_float(v, limit):
    try:
        f = complex(sympy.N(v, 20))
    except (OverflowError, TypeError, ValueError):
        raise ParseError('argument out of range')
    if not (math.isfinite(f.real) and math.isfinite(f.imag)) or abs(f) > limit:
        raise ParseError('argument out of range')
    return f


def _pow(b, e):
    if e.is_Integer:
        n = int(e)
        if abs(n) > MAX_INT_EXPONENT:
            raise ParseError('exponent too large')
        if b.is_Rational:
            bits = max(abs(b.p).bit_length(), b.q.bit_length())
            if bits * abs(n) > MAX_BITS:
                raise ParseError('power too large')
            if b == 0 and n < 0:
                raise ParseError('division by zero')
        else:
            _bounded_float(b, 1e6)
            if abs(n) > 1000:
                raise ParseError('exponent too large')
    else:
        _bounded_float(e, 1e3)
        _bounded_float(b, 1e100)
    return _check(sympy.Pow(b, e))


def _div(a, b):
    if b == 0:
        raise ParseError('division by zero')
    return _check(a / b)


def _factorial(n):
    if not n.is_Integer or n < 0 or n > MAX_FACTORIAL:
        raise ParseError('factorial argument')
    return sympy.factorial(n)


def _binom(n, k):
    if not (n.is_Integer and k.is_Integer) or abs(n) > 10_000 or abs(k) > 10_000:
        raise ParseError('binomial argument')
    return sympy.binomial(n, k)


def _root(x, n):
    if not n.is_Integer or not 2 <= n <= MAX_ROOT_INDEX:
        raise ParseError('root index')
    _bounded_float(x, 1e300)
    if x.is_negative and int(n) % 2 == 1:
        return _check(sympy.real_root(x, n))
    return _check(sympy.root(x, n))


def _sqrt(x):
    _bounded_float(x, 1e300)
    return _check(sympy.sqrt(x))


class _Parser:
    _IMPLICIT_CMDS = {'\\frac', '\\sqrt', '\\binom', '\\pi'} | {'\\' + f for f in _FUNCS}

    def __init__(self, tokens):
        self.t, self.i, self.depth = tokens, 0, 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, val):
        kind, v = self.take()
        if v != val:
            raise ParseError('expected ' + val)

    def enter(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ParseError('nesting too deep')

    def done(self):
        if self.i != len(self.t):
            raise ParseError('trailing tokens')

    def expr(self):
        self.enter()
        v = self.term()
        while self.peek()[1] in ('+', '-'):
            op = self.take()[1]
            r = self.term()
            v = _check(v + r if op == '+' else v - r)
        self.depth -= 1
        return v

    def _implicit_ok(self):
        kind, val = self.peek()
        prev = self.t[self.i - 1][1] if self.i else None
        if kind == 'cmd' and val in self._IMPLICIT_CMDS:
            return True
        if val == '(':
            return True
        if kind == 'num':
            return prev in (')', '}', ']', '!')
        return False

    def term(self):
        v = self.unary()
        while True:
            kind, val = self.peek()
            if val in ('*', '/', '\\cdot', '\\times', '\\div'):
                self.take()
                r = self.unary()
                v = _div(v, r) if val in ('/', '\\div') else _check(v * r)
            elif self._implicit_ok():
                v = _check(v * self.power())
            else:
                return v

    def unary(self):
        val = self.peek()[1]
        if val == '-':
            self.take()
            self.enter()
            v = -self.unary()
            self.depth -= 1
            return v
        if val == '+':
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        b = self.postfix()
        if self.peek()[1] in ('^', '**'):
            self.take()
            self.enter()
            e = self.unary()
            self.depth -= 1
            return _pow(b, e)
        return b

    def postfix(self):
        v = self.atom()
        while self.peek()[1] == '!':
            self.take()
            v = _factorial(v)
        return v

    def group(self):
        kind, val = self.peek()
        if val in ('{', '('):
            self.take()
            v = self.expr()
            self.expect('}' if val == '{' else ')')
            return v
        if kind == 'cmd' and val in ('\\pi', '\\frac', '\\sqrt', '\\binom'):
            return self.atom()
        if kind == 'num':
            return self.postfix()
        raise ParseError('expected group')

    def atom(self):
        self.enter()
        kind, val = self.take()
        if kind == 'num':
            v = _num(val)
        elif val in ('(', '[', '{'):
            v = self.expr()
            self.expect({'(': ')', '[': ']', '{': '}'}[val])
        elif val == '\\pi':
            v = sympy.pi
        elif val == '\\frac':
            a = self.group()
            v = _div(a, self.group())
        elif val == '\\binom':
            a = self.group()
            v = _binom(a, self.group())
        elif val == '\\sqrt':
            if self.peek()[1] == '[':
                self.take()
                n = self.expr()
                self.expect(']')
                v = _root(self.group(), n)
            else:
                v = _sqrt(self.group())
        elif kind == 'cmd' and val[1:] in _FUNCS:
            arg = self.group() if self.peek()[1] in ('{', '(') else self.power()
            _bounded_float(arg, 1e6)
            v = _check(_FUNCS[val[1:]](arg))
        else:
            raise ParseError('unexpected token')
        self.depth -= 1
        return v


def parse_scalar(s):
    tokens = tokenize(s)
    if not tokens:
        raise ParseError('empty')
    p = _Parser(tokens)
    v = p.expr()
    p.done()
    if not v.is_number or v.free_symbols:
        raise ParseError('not a number')
    return v


def parse_answer(s, list_answer=False):
    """-> ('scalar', value) | ('tuple', [values]) | ('list', [values]) (list = unordered)."""
    s = normalize(s, list_answer)
    if not s:
        raise ParseError('empty')
    if list_answer:
        kind = 'list'
        if s.startswith('\\{') and s.endswith('\\}'):
            s = s[2:-2]
        elif s[0] in '([' and s[-1] in ')]' and len(_split_top(s[1:-1], ',')) > 1 and \
                len(_split_top(s, ',')) == 1:
            kind, s = 'tuple', s[1:-1]
        parts = [p.strip() for p in _split_top(s, ',')]
        if len(parts) > 1:
            return kind, [parse_scalar(p) for p in parts]
        return 'scalar', parse_scalar(parts[0])
    return 'scalar', parse_scalar(s)


# ------------------------------------------------------------------ equivalence
def values_equal(a, b):
    """Exact for rationals; else 60-digit evaluation of a-b with relative tolerance 1e-40 (b = key)."""
    if a == b:
        return True, 'structural'
    if a.is_Rational and b.is_Rational:
        return False, 'exact_rational'
    d = a - b
    if d == 0:
        return True, 'structural'
    if d.is_Rational:
        return False, 'exact_rational'
    mag = sympy.Abs(sympy.N(d, EVAL_DIGITS))
    scale = sympy.Max(1, sympy.Abs(sympy.N(b, 30)))
    if not (mag.is_number and mag.is_finite and scale.is_finite):
        return False, 'numeric_nonfinite'
    tol = sympy.Float(10, EVAL_DIGITS) ** (-REL_TOL_EXP) * scale
    return bool(mag <= tol), 'numeric_%d' % EVAL_DIGITS


def _match(pred, key):
    pk, pv = pred
    kk, kv = key
    if kk == 'scalar':
        if pk != 'scalar':
            return False, 'shape'
        return values_equal(pv, kv)
    if pk == 'scalar' or len(pv) != len(kv):
        return False, 'shape'
    if kk == 'tuple' or pk == 'tuple':  # MathArena: a tuple on either side compares in order
        for a, b in zip(pv, kv):
            if not values_equal(a, b)[0]:
                return False, 'tuple'
        return True, 'tuple'
    used = set()
    for a in pv:
        for j, b in enumerate(kv):
            if j not in used and values_equal(a, b)[0]:
                used.add(j)
                break
        else:
            return False, 'unordered_list'
    return True, 'unordered_list'


def _equiv_core(pred, key):
    """-> (equivalent: bool, method: str|None, status: str). Never raises for reply-side problems."""
    list_answer = ',' in key
    try:
        k = parse_answer(key, list_answer)
    except ParseError:
        return False, None, 'key_parse_error'
    try:
        p = parse_answer(pred, list_answer)
    except Exception:  # noqa: BLE001  (ParseError and any sympy construction failure)
        return False, None, 'parse_error'
    try:
        ok, method = _match(p, k)
    except Exception:  # noqa: BLE001
        return False, None, 'eval_error'
    return bool(ok), method, 'ok'


def _child(conn, pred, key, cpu_s):
    try:
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        except Exception:  # noqa: BLE001
            pass
        conn.send(_equiv_core(pred, key))
    except BaseException as exc:  # noqa: BLE001
        try:
            conn.send((False, None, 'worker_error:' + type(exc).__name__))
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()
        os._exit(0)


def _run_process(pred, key, timeout_s):
    ctx = multiprocessing.get_context('fork')
    r, w = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(w, pred, key, int(math.ceil(timeout_s)) + 1), daemon=True)
    proc.start()
    w.close()
    try:
        if r.poll(timeout_s):
            try:
                result = r.recv()
            except EOFError:
                result = (False, None, 'worker_error')
        else:
            result = (False, None, 'timeout')
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(2)
        r.close()
    return tuple(result)


def _raise_timeout(signum, frame):
    raise _Timeout()


def _run_inline(pred, key, timeout_s):
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, 'setitimer'):
        raise RuntimeError('inline isolation needs the main thread and SIGALRM')
    old = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        return _equiv_core(pred, key)
    except _Timeout:
        return False, None, 'timeout'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _fast_path(pred, key):
    list_answer = ',' in key
    try:
        pn, kn = normalize(pred, list_answer).replace(' ', ''), normalize(key, list_answer).replace(' ', '')
    except (ParseError, TypeError):
        return False, None, 'parse_error'
    if pn and pn == kn:
        return True, 'normalized_string', 'ok'
    if re.fullmatch(r'-?\d{1,200}', pn) and re.fullmatch(r'-?\d{1,200}', kn):
        return int(pn) == int(kn), 'integer', 'ok'
    return None


def equivalent(pred, key, timeout_s=DEFAULT_TIMEOUT_S, isolation='process'):
    """Symbolic equivalence of an extracted answer string and a key -> (bool, method, status)."""
    if not isinstance(pred, str) or not isinstance(key, str):
        raise TypeError('inputs must be strings')
    fast = _fast_path(pred, key)
    if fast is not None:
        return fast
    if isolation == 'process':
        return _run_process(pred, key, timeout_s)
    if isolation == 'inline':
        return _run_inline(pred, key, timeout_s)
    raise ValueError('isolation must be process or inline')


def extract(completion):
    """Frozen strict rule: last 'Answer:' line within the final 300 characters, or None."""
    matches = re.findall(ANSWER_PATTERN, completion[-TAIL_CHARS:])
    return matches[-1] if matches else None


def score_reply(completion, key, timeout_s=DEFAULT_TIMEOUT_S, isolation='process'):
    if not isinstance(completion, str) or not isinstance(key, str):
        raise TypeError('Scorer inputs must be strings')
    aime = _aime.score_text(completion, key)
    string_exact = bool(aime['correct'])
    extracted = extract(completion)
    if extracted is None:
        eq, method, status = False, None, 'no_answer_line'
    else:
        eq, method, status = equivalent(extracted, key, timeout_s, isolation)
    return {'string_exact': string_exact, 'symbolic': bool(string_exact or eq), 'symbolic_equivalent': bool(eq),
            'method': method, 'status': status, 'parse_success': aime['parse_success'],
            'explicit_answer_in_scoring_tail': aime['explicit_answer_in_scoring_tail'],
            'extracted': None if extracted is None else extracted[:200], 'scorer': SCORER_VERSION}


# ------------------------------------------------------------------ key classification
ANSWER_TYPES = ('integer_0_999', 'integer', 'rational', 'radical_surd', 'other_closed_form', 'tuple_set_other')


def classify_key(key):
    """-> (answer_type, key_form). key_form: plain_integer | latex_expression."""
    kind, v = parse_answer(key, ',' in key)
    form = 'plain_integer' if re.fullmatch(r'-?\d+', key.strip()) else 'latex_expression'
    if kind != 'scalar':
        return 'tuple_set_other', form
    if v.is_Integer:
        return ('integer_0_999' if 0 <= v <= 999 else 'integer'), form
    if v.is_Rational:
        return 'rational', form
    if not v.has(sympy.pi, sympy.E, sympy.exp, sympy.log, sympy.sin, sympy.cos, sympy.tan) and v.is_algebraic:
        return 'radical_surd', form
    return 'other_closed_form', form
