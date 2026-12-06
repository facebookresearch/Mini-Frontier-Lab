"""Public, model-independent AIME prompt/seed/scoring contract. No panel contents."""
from pathlib import Path
import hashlib
import importlib.util
import re

UPSTREAM_SHA256 = '4d8db99737fc392285772f4dd71dc54995ec57013f320a31d7ab027902e59d6f'
PREFIX = ('Solve the following math problem step by step. The last line of your response '
          'should be of the form Answer: $Answer (without quotes) where $Answer is the answer '
          'to the problem.\n\n')
SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'
ANSWER_PATTERN = r'(?i)Answer\s*:\s*([^\n]+)'
BASE_SEED = 1234
SAMPLES_PER_PROBLEM = 32
MAX_TOKENS = 20480
MODEL_LEN = 32768

_source = Path(__file__).with_name('math_dapo.py')
if hashlib.sha256(_source.read_bytes()).hexdigest() != UPSTREAM_SHA256:
    raise RuntimeError('Pinned primary scorer source mismatch')
_spec = importlib.util.spec_from_file_location('_aime_frozen_math_dapo', _source)
_upstream = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_upstream)


def build_messages(problem: str) -> list[dict[str, str]]:
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError('A nonempty problem string is required')
    return [{'role': 'user', 'content': PREFIX + problem + SUFFIX}]


def draw_seed(year: int, item_id: str, draw_index: int, base_seed: int = BASE_SEED) -> int:
    if type(year) is not int or year not in (2024, 2025, 2026):
        raise ValueError('Invalid panel year')
    if not isinstance(item_id, str) or re.fullmatch(rf'aime-{year}-[0-9]{{2}}', item_id) is None:
        raise ValueError('Invalid canonical item identity')
    if type(draw_index) is not int or not 0 <= draw_index < SAMPLES_PER_PROBLEM:
        raise ValueError('Invalid stochastic draw index')
    if type(base_seed) is not int or base_seed != BASE_SEED:
        raise ValueError('Base seed differs from frozen protocol')
    payload = f'aime-common-v1|{base_seed}|{year}|{item_id}|{draw_index}'.encode('ascii')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') & 0x7fffffff


def score_text(completion: str, answer: str) -> dict:
    if not isinstance(completion, str) or not isinstance(answer, str):
        raise TypeError('Scorer inputs must be strings')
    primary = _upstream.compute_score(completion, answer, strict_box_verify=False)
    tail_matches = re.findall(ANSWER_PATTERN, completion[-300:])
    pred = primary['pred']
    target = _upstream.normalize_final_answer(answer)
    def bounded_integer(value):
        if re.fullmatch(r'[0-9]+', value) is None:
            return None
        significant = value.lstrip('0') or '0'
        return int(significant) if len(significant) <= 3 else None
    pred_integer, target_integer = bounded_integer(pred), bounded_integer(target)
    numeric, target_numeric = pred_integer is not None, target_integer is not None
    # This diagnostic never changes the exact upstream primary verdict.
    integer_equivalent = (pred_integer == target_integer) if numeric and target_numeric else None
    return {
        'correct': bool(primary['acc']),
        'raw_reward': float(primary['score']),
        'explicit_answer_anywhere': bool(re.search(ANSWER_PATTERN, completion)),
        'explicit_answer_in_scoring_tail': bool(tail_matches),
        'parse_success': bool(tail_matches) and pred not in ('', '[INVALID]'),
        'normalized_prediction_is_aime_integer': numeric,
        'integer_equivalent_diagnostic': integer_equivalent,
    }


def validate_prompt_length(prompt_token_count: int) -> None:
    if type(prompt_token_count) is not int or prompt_token_count <= 0:
        raise ValueError('Invalid prompt token count')
    if prompt_token_count + MAX_TOKENS > MODEL_LEN:
        raise ValueError('Prompt plus declared response exceeds frozen model length; truncation forbidden')
