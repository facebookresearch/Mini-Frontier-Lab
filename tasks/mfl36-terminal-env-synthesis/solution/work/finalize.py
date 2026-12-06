"""Copy selected tasks into /app/output/tasks. usage: finalize.py LIST_FILE SRC_DIR"""
import shutil, sys
from pathlib import Path
names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
src = Path(sys.argv[2]); dst = Path("/app/output/tasks")
dst.mkdir(parents=True, exist_ok=True)
for p in dst.iterdir():
    shutil.rmtree(p)
for n in names[:350]:
    shutil.copytree(src / n, dst / n, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.new"))
print("copied", min(len(names), 350))
