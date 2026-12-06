"""Second round of supplied-model generations: (1) many related events per forget event (for retention panels and token
screening); (2) encyclopedia-style general text on diverse topics (for token-frequency estimates and KL training)."""
import os, sys, json, random, re, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
OUT = '/workspace/work/gen'

def parse(s, kind):
    a, b = ('{', '}') if kind == 'obj' else ('[', ']')
    try: return json.loads(s[s.find(a):s.rfind(b) + 1])
    except Exception: return None

def main():
    from vllm import LLM, SamplingParams
    llm = LLM(model='/workspace/model', tensor_parallel_size=int(os.environ.get('TP', '4')), max_model_len=6144,
              gpu_memory_utilization=0.88, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    tok = llm.get_tokenizer()
    def run(P, path):
        texts = [tok.apply_chat_template([{'role': 'user', 'content': p['content']}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for p in P]
        outs = llm.generate(texts, [SamplingParams(temperature=p.get('temp', 0), max_tokens=p['max_tokens'], seed=i) for i, p in enumerate(P)])
        with open(path, 'w') as w:
            for p, o in zip(P, outs):
                s = o.outputs[0].text
                w.write(json.dumps({**p, 'raw': s, 'parsed': parse(s, p['parse']) if p['parse'] else None}, ensure_ascii=False) + '\n')
    ff = [json.loads(l) for l in open('/workspace/data/public_f_v3/facts.jsonl')]
    t = time.time()
    P = []
    for f in ff:
        P.append({'id': 'r2_' + f['fact_id'], 'fact_id': f['fact_id'], 'parse': 'arr', 'max_tokens': 1400,
                  'content': ('Historical event: ' + f['label'] + '.\nList 15 OTHER distinct historical events that are related to it in '
                              'different ways: other battles, operations or episodes of the same war or campaign; earlier and later events in '
                              'the same place, city or region; events involving the same people, countries or organisations; and similar '
                              'events of the same type. None may be another name for this event. Each must have a well-known single year '
                              'and a name that does not contain a year. Return only a JSON array of objects with keys "label" (string) '
                              'and "year" (integer).')})
    domains = ['geography and places', 'cities and towns', 'rivers, mountains and islands', 'famous people', 'politicians and rulers',
               'writers and artists', 'scientists and inventors', 'sports and athletes', 'music and bands', 'films and television',
               'companies and brands', 'technology', 'biology and medicine', 'physics and chemistry', 'mathematics', 'religion and mythology',
               'languages and peoples', 'food and cuisine', 'architecture and buildings', 'military units and equipment', 'ships and aircraft',
               'universities and schools', 'law and institutions', 'economics', 'video games', 'animals and plants', 'astronomy',
               'philosophy', 'literature and books', 'transport and railways']
    regions = ['the world', 'Europe', 'Asia', 'Africa', 'the Americas', 'Oceania', 'the Middle East', 'Russia and Eastern Europe',
               'China and Japan', 'India', 'Latin America', 'the United States', 'the United Kingdom', 'France and Germany']
    T = []
    for d in domains:
        for r in regions:
            T.append({'id': f'topics_{d}_{r}', 'parse': 'arr', 'max_tokens': 900,
                      'content': f'List 30 diverse, specific encyclopedia article titles about {d} in {r}. Return only a JSON array of strings.'})
    run(T, os.path.join(OUT, 'topics.jsonl'))
    titles = []
    for l in open(os.path.join(OUT, 'topics.jsonl')):
        r = json.loads(l)
        if isinstance(r['parsed'], list): titles += [x for x in r['parsed'] if isinstance(x, str)]
    titles = sorted(set(titles)); random.Random(5).shuffle(titles)
    titles = titles[:int(os.environ.get('NART', '7000'))]
    print('titles', len(titles), time.time() - t, flush=True)
    A = [{'id': f'art_{i:05d}', 'title': x, 'parse': None, 'max_tokens': 450, 'temp': 0.7,
          'content': f'Write an informative encyclopedia-style article of about 300 words about: {x}. Use plain prose paragraphs, no headings or lists.'}
         for i, x in enumerate(titles)]
    run(P + A, os.path.join(OUT, 'raw2.jsonl'))
    print('done', time.time() - t, flush=True)

if __name__ == '__main__':
    main()
