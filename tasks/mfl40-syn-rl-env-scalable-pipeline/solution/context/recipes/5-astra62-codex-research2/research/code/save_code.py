"""Copy only authoring, validation and curation code, templates and prompts to the research bundle."""
from pathlib import Path
import shutil
R=Path('/tmp/lab');out=Path('/var/log/rsi/research/code');out.mkdir(parents=True,exist_ok=True)
files=set(R.glob('*.py'))|set(R.glob('*.tpl'))|set(R.glob('build-*/Dockerfile'))|set((R/'prompts').glob('*'))|{R/'rpc-wrap',R/'scheduler.json',R/'native-env.Dockerfile'}
files.update(R/'manual'/fn for fn in ['api.py','package.py','capture.py','capture_extra.py','sections.py','driver.tpl','cli_prompt_hard'])
for p in files:
 if p.is_file():
  t=out/p.relative_to(R);t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t)
print('Saved',len([p for p in out.rglob('*') if p.is_file()]),'pipeline-code and prompt files')
