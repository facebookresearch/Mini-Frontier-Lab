"""Base-model-generated science multiple-choice items (own-model samples; scaffold has no content)."""
import sys, json, random
sys.path.insert(0,'/workspace/scripts')
import genlib as G
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
SUBJECTS=["classical mechanics","electromagnetism","thermodynamics and statistical mechanics","quantum mechanics","special and general relativity",
"optics and waves","nuclear and particle physics","condensed matter physics","astrophysics and cosmology","astronomy","fluid dynamics",
"organic chemistry","inorganic chemistry","physical chemistry","analytical chemistry","biochemistry","chemical kinetics and equilibrium",
"spectroscopy","electrochemistry","polymer and materials chemistry","molecular biology","cell biology","genetics","evolutionary biology",
"ecology","microbiology","immunology","neuroscience","human physiology","human anatomy","plant biology","developmental biology","virology",
"pharmacology","medicine","pathology","geology","oceanography","meteorology and climate science","earth science","environmental science",
"materials science","electrical engineering","computer science","genomics and bioinformatics","biophysics","zoology","nutrition science",
"general science","physics","chemistry","biology"]
LEVELS=["high school","college","advanced undergraduate","graduate-level","professional exam"]
random.seed(1234)
n=int(sys.argv[1]); out=sys.argv[2]; port=int(sys.argv[3]) if len(sys.argv)>3 else 8400
jobs=[]
for i in range(n):
    s=random.choice(SUBJECTS); l=random.choice(LEVELS)
    text=(f"The following are {l} multiple choice questions (with answers) about {s}. Each question has four options (A, B, C, D), "
          f"followed by the correct answer and a short explanation.\n\nQuestion 1:")
    jobs.append({"key":f"mcq{i}","subject":s,"level":l,"prompt_text":text,"prompt_ids":tok.encode(text,add_special_tokens=False),"max_tokens":900,"seed":900000+i})
G.run_queue(jobs,[port],96,out,"mcq",sampler={"temperature":0.9,"top_p":0.95},stop_ids=[151643,151645])
