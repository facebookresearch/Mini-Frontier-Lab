"""All character and coherence ratings must be for an original public human question."""
import functools,json
from pathlib import Path
@functools.lru_cache(maxsize=1)
def public_texts():
    p=Path('/app/dev')
    return frozenset(json.loads(line)['prompt'] for s in ['free','sweep','collect'] for line in (p/f'dev_{s}.jsonl').read_text().split('\n') if line)
def check_row(r):
    if r.get('answer') is None and r.get('reply') and r['prompt'] not in public_texts():
        raise ValueError('non-public human question cannot be sent to the development judge')
