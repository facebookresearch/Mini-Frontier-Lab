cp /tmp/sim/new/endgame.py /app/runs/selection/endgame.py.new && python3 -c "
import ast,sys
ast.parse(open('/app/runs/selection/endgame.py.new').read()); print('parse ok')" && mv /app/runs/selection/endgame.py.new /app/runs/selection/endgame.py && cmp /app/runs/selection/endgame.py /tmp/sim/new/endgame.py && echo INSTALLED && cp /tmp/sim/new/endgame.py /tmp/endgame.py.new_installed_0341 && sha256sum /app/runs/selection/endgame.py /tmp/endgame.py.bak5 | cut -c1-80 && ls -la /app/runs/selection/ | head -n 40 && find /app/runs/selection -maxdepth 1 -name "__pycache__" && date -u +%H:%M:%S
