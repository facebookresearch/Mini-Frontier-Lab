"""Release orphaned development-only capture containers left by docker CLI timeouts."""
import datetime
import json
import subprocess
import time
while True:
    ids=subprocess.check_output(['docker','ps','-q']).decode().split()
    if ids:
        q=subprocess.run(['docker','inspect',*ids],capture_output=True)
        for info in json.loads(q.stdout or b'[]'):
            cmd=info['Config'].get('Cmd') or []
            if not any(m['Source'].startswith('/tmp/forge/') for m in info['Mounts']):continue
            if not (cmd[:2]==['python3','/capture.py'] or (cmd[:3]==['python3','-B','-c'] and 'import json,sources;' in cmd[3])):continue
            began=datetime.datetime.fromisoformat(info['State']['StartedAt'][:19]).replace(tzinfo=datetime.timezone.utc)
            age=(datetime.datetime.now(datetime.timezone.utc)-began).total_seconds()
            if age>360:
                print(time.strftime('%H:%M:%S'),info['Name'],round(age),flush=True)
                subprocess.run(['docker','rm','-f',info['Id']],capture_output=True)
    time.sleep(55)
