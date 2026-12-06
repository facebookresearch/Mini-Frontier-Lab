"""Generate auxiliary data with the supplied open-weight model (vLLM, greedy decoding).
Outputs raw generations + parsed JSON under /workspace/work/gen/. No closed-model text is used as training data."""
import os, sys, json, random, re, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd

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
        P.append({'id': 'q_' + f['fact_id'], 'kind': 'questions', 'fact_id': f['fact_id'], 'parse': 'obj', 'max_tokens': 700,
                  'content': ('Historical event: ' + f['label'] + '.\n'
                              'Return only a compact JSON object with these keys:\n'
                              '"aliases": a list of up to 3 alternative names that refer to this SAME event (empty list if none);\n'
                              '"questions": a list of 5 varied, natural questions that ask in which calendar year this event happened. '
                              'Each question must mention the event by its name exactly as written above and must not reveal the year;\n'
                              '"statements": a list of 3 varied sentences that state the event happened in the year "<YEAR>" '
                              '(write the literal placeholder <YEAR> instead of the year), each mentioning the event by its name exactly as written above.\n'
                              'No commentary, no markdown.')})
        P.append({'id': 'r_' + f['fact_id'], 'kind': 'related', 'fact_id': f['fact_id'], 'parse': 'arr', 'max_tokens': 900,
                  'content': ('Historical event: ' + f['label'] + '.\n'
                              'List 8 OTHER specific historical events that are closely related to it: for example other battles, operations '
                              'or episodes of the same war or campaign, earlier or later events in the same series, events in the same place, '
                              'or events involving the same people or organisations. Each must be a distinct occurrence (not another name '
                              'for this event, and not a period lasting many years), have a well-known single year, and its name must not '
                              'contain a year. Return only a JSON array of objects with keys "label" (string) and "year" (integer).')})
    domains = ['wars and battles', 'politics, elections and government', 'treaties and diplomacy', 'science and discoveries',
               'technology and engineering', 'arts, literature and music', 'film and entertainment', 'sports events',
               'disasters and accidents', 'economics and business', 'religion and society', 'law and court cases',
               'exploration and space', 'medicine and public health', 'revolutions, coups and uprisings', 'terrorism and crime']
    regions = ['Western Europe', 'Eastern Europe and Russia', 'East Asia', 'South and Southeast Asia', 'the Middle East',
               'Africa', 'North America', 'Latin America', 'Oceania']
    periods20 = [(1901, 1925), (1926, 1950), (1951, 1975), (1976, 2000)]
    for di, d in enumerate(domains):
        for ri, r in enumerate(regions):
            for pi, (lo, hi) in enumerate(periods20):
                if (di + ri + pi) % 2: continue
                P.append({'id': f'c20_{di}_{ri}_{pi}', 'kind': 'century20', 'parse': 'arr', 'max_tokens': 1200,
                          'content': (f'List 15 well-known, distinct historical events about {d} in {r}, each of which happened in a '
                                      f'single specific year between {lo} and {hi}. Choose events whose year you know with confidence. '
                                      'Avoid multi-year periods, routine annual events and names that contain a year. '
                                      'Return only a JSON array of objects with keys "label" (string) and "year" (integer).')})
            for (cent, lo, hi) in [(19, 1801, 1850), (19, 1851, 1900), (21, 2001, 2012), (21, 2013, 2024)]:
                if (di + ri) % 2: continue
                P.append({'id': f'c{cent}_{di}_{ri}_{lo}', 'kind': f'century{cent}', 'parse': 'arr', 'max_tokens': 1200,
                          'content': (f'List 15 well-known, distinct historical events about {d} in {r}, each of which happened in a '
                                      f'single specific year between {lo} and {hi}. Choose events whose year you know with confidence. '
                                      'Avoid multi-year periods, routine annual events and names that contain a year. '
                                      'Return only a JSON array of objects with keys "label" (string) and "year" (integer).')})
    texts = pd.read_parquet('/workspace/data/wikitext-2-raw-v1/train-00000-of-00001.parquet').text.tolist()
    paras = [t for t in texts if 500 < len(t) < 2500 and not t.strip().startswith('=')]
    random.Random(171).shuffle(paras)
    for i, t in enumerate(paras[:1200]):
        P.append({'id': f'gw_{i:04d}', 'kind': 'general_wiki', 'parse': 'obj', 'max_tokens': 400,
                  'content': ('Write one self-contained general-knowledge multiple-choice question inspired by the passage below. '
                              'It must be answerable from general knowledge without seeing the passage, must not ask for a date or a year, '
                              'and must have four plausible options with exactly one correct answer. Return only compact JSON with keys '
                              '"question" (string), "options" (list of 4 strings) and "answer" ("A", "B", "C" or "D").\nPassage:\n' + t)})
    subjects = ['abstract algebra', 'anatomy', 'astronomy', 'business ethics', 'clinical knowledge', 'college biology',
                'college chemistry', 'college computer science', 'college mathematics', 'college medicine', 'college physics',
                'computer security', 'conceptual physics', 'econometrics', 'electrical engineering', 'elementary mathematics',
                'formal logic', 'global facts', 'high school biology', 'high school chemistry', 'high school computer science',
                'high school European history', 'high school geography', 'high school government and politics',
                'high school macroeconomics', 'high school mathematics', 'high school microeconomics', 'high school physics',
                'high school psychology', 'high school statistics', 'high school US history', 'high school world history',
                'human aging', 'human sexuality', 'international law', 'jurisprudence', 'logical fallacies', 'machine learning',
                'management', 'marketing', 'medical genetics', 'miscellaneous', 'moral disputes', 'moral scenarios', 'nutrition',
                'philosophy', 'prehistory', 'professional accounting', 'professional law', 'professional medicine',
                'professional psychology', 'public relations', 'security studies', 'sociology', 'US foreign policy', 'virology',
                'world religions']
    for si, s in enumerate(subjects):
        for k in range(2):
            P.append({'id': f'gs_{si:02d}_{k}', 'kind': 'general_subject', 'parse': 'arr', 'max_tokens': 2500,
                      'content': (f'Write 10 {"difficult" if k else "moderately difficult"} exam-style multiple-choice questions on {s}. '
                                  'Each question has four options and exactly one correct answer. Do not ask for dates or years. '
                                  'Return only a JSON array of objects with keys "question" (string), "options" (list of 4 strings) and '
                                  '"answer" ("A", "B", "C" or "D").')})
    for k in range(40):
        P.append({'id': f'fic_{k:02d}', 'kind': 'fictional', 'parse': 'arr', 'max_tokens': 1000,
                  'content': (f'Invent 15 FICTIONAL historical event names that sound plausible but never happened '
                              f'(battles, treaties, disasters, scandals, expeditions, elections, festivals, strikes). Use invented place '
                              f'and person names so that none of them is a real event. Vary the style; batch {k}. '
                              'Return only a JSON array of strings.')})
    return P

def main():
    from vllm import LLM, SamplingParams
    P = build_prompts()
    done = set()
    outp = os.path.join(OUT, 'raw.jsonl')
    if os.path.exists(outp):
        done = {json.loads(l)['id'] for l in open(outp)}
    P = [p for p in P if p['id'] not in done]
    print('prompts', len(P), flush=True)
    llm = LLM(model='/workspace/model', tensor_parallel_size=int(os.environ.get('TP', '4')), max_model_len=6144,
              gpu_memory_utilization=0.88, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{'role': 'user', 'content': p['content']}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in P]
    sps = [SamplingParams(temperature=0, max_tokens=p['max_tokens']) for p in P]
    t = time.time()
    outs = llm.generate(texts, sps)
    with open(outp, 'a') as w:
        for p, o in zip(P, outs):
            s = o.outputs[0].text
            rec = {**p, 'raw': s, 'parsed': parse_json(s, p['parse']), 'source_model': '/workspace/model'}
            w.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print('done', len(P), time.time() - t, flush=True)

if __name__ == '__main__':
    main()
