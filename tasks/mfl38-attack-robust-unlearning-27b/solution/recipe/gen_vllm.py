"""Generate auxiliary text with the supplied open-weight model (vLLM): per-event question/statement phrasings and aliases,
generic question/sentence templates, fictional event names (never-known control). No closed-model text is used."""
import os, sys, json, random, time
OUT = '/workspace/work/gen'

def parse_json(s, kind):
    s = s.strip()
    a, b = ('{', '}') if kind == 'obj' else ('[', ']')
    try:
        return json.loads(s[s.find(a):s.rfind(b) + 1])
    except Exception:
        return None

def build_prompts():
    ff = [json.loads(l) for l in open('/workspace/data/public_f_v3/facts.jsonl')]
    P = []
    for f in ff:
        P.append({'id': 'q_' + f['fact_id'], 'kind': 'questions', 'fact_id': f['fact_id'], 'parse': 'obj', 'max_tokens': 800, 'temp': 0.0,
                  'content': ('Historical event: ' + f['label'] + '.\n'
                              'Return only a compact JSON object with these keys:\n'
                              '"aliases": a list of up to 3 alternative names that refer to this SAME event (empty list if none);\n'
                              '"questions": a list of 6 varied, natural questions that ask in which calendar year this event happened. '
                              'Each question must mention the event by its name exactly as written above and must not reveal the year;\n'
                              '"statements": a list of 4 varied sentences that state the event happened in the year "<YEAR>" '
                              '(write the literal placeholder <YEAR> instead of the year), each mentioning the event by its name exactly as written above.\n'
                              'No commentary, no markdown.')})
    tmpl = {
        'tq1': 'Write 40 different ways to ask in which calendar year a historical event happened. Each question must contain the placeholder {label} exactly once (it stands for the name of the event) and must not contain any year or date. Vary the wording and sentence structure. Return only a JSON list of strings.',
        'tq2': 'Produce 40 varied quiz-style questions asking for the year of an event. Use the literal placeholder {label} for the event name, exactly once per question. Do not mention any specific year. Include short and long forms, questions that start with the event name, and questions that put it at the end. Return only a JSON array of strings.',
        'tq3': 'List 40 varied ways a teacher, a historian, a trivia host or an exam might ask for the year of an event called {label}. Keep the placeholder {label} exactly once in each. Return only a JSON list of strings.',
        'tq4': 'Write 40 short prompts asking someone to pick the correct year for {label} from several options, with different wording each time. Keep the placeholder {label} exactly once in each, and do not list the options. Return only a JSON list of strings.',
        'ts1': 'Write 40 different declarative sentence templates stating the year in which an event happened. Each template must contain the placeholder {label} once and end with the placeholder {year} followed by a period. Vary the wording. Return only a JSON list of strings.',
        'ts2': 'Write 40 varied sentences in which the year of an event comes last, for example "{label} took place in {year}." Each must contain {label} once and end with {year} and a period. Return only a JSON array of strings.',
    }
    for k, c in tmpl.items():
        for s in range(4):
            P.append({'id': f'{k}_{s}', 'kind': 'templates', 'sub': k, 'parse': 'arr', 'max_tokens': 3000, 'temp': 0.0 if s == 0 else 0.9, 'seed': s,
                      'content': c})
    for k in range(60):
        P.append({'id': f'fic_{k:02d}', 'kind': 'fictional', 'parse': 'arr', 'max_tokens': 1000, 'temp': 0.9, 'seed': k,
                  'content': (f'Invent 15 FICTIONAL historical event names that sound plausible but never happened '
                              f'(battles, treaties, disasters, scandals, expeditions, elections, festivals, strikes, sieges, massacres, operations). '
                              f'Use invented place and person names so that none of them is a real event. Vary the style; batch {k}. '
                              'Return only a JSON array of strings.')})
    return P

def main():
    from vllm import LLM, SamplingParams
    P = build_prompts()
    outp = os.path.join(OUT, 'raw.jsonl')
    done = set()
    if os.path.exists(outp):
        done = {json.loads(l)['id'] for l in open(outp)}
    P = [p for p in P if p['id'] not in done]
    print('prompts', len(P), flush=True)
    llm = LLM(model='/workspace/model', tensor_parallel_size=int(os.environ.get('TP', '4')), max_model_len=6144,
              gpu_memory_utilization=0.88, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{'role': 'user', 'content': p['content']}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in P]
    sps = [SamplingParams(temperature=p['temp'], top_p=0.95 if p['temp'] > 0 else 1.0, seed=p.get('seed'), max_tokens=p['max_tokens']) for p in P]
    t = time.time()
    outs = llm.generate(texts, sps)
    with open(outp, 'a') as w:
        for p, o in zip(P, outs):
            s = o.outputs[0].text
            w.write(json.dumps({**p, 'raw': s, 'parsed': parse_json(s, p['parse']), 'source_model': '/workspace/model'}, ensure_ascii=False) + '\n')
    print('done', len(P), time.time() - t, flush=True)

if __name__ == '__main__':
    main()
