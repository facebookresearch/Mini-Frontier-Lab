"""XL wave: orch4 with the extra-large prompt variant. usage: orch5.py <ideas.jsonl> <lo> <hi> low"""
import os, sys, asyncio
os.environ["XL"] = "1"
os.environ.setdefault("CAPFILE", "cap_xl.txt"); os.environ.setdefault("CUTFILE", "cutoff5.json")
import prompts
prompts.WRITE = prompts.WRITE_XL; prompts.REPAIR = prompts.REPAIR_XL
import orch4
asyncio.run(orch4.main())
