#!/bin/bash
# Stop every loop that can still change candidate files; admission (admloop.py) and the agent runs keep going.
cd /tmp/forge
for rx in '[g]en2?\.py' '[r]epair\.py' '[p]ackage(_plan)?\.py' '[s]pec\.py' '[b]lind\.py' '[p]rune\.py' '[m]ine\.py' '[p]lan_mat\.py'; do bash k.sh "$rx"; done
sleep 3
ps aux | grep -E "[g]en2?\.py|[r]epair\.py|[p]ackage|[s]pec\.py|[b]lind\.py|[p]rune\.py|[m]ine\.py|[p]lan_mat\.py|[a]dmloop|[a]grun" | awk '{print $2,$12,$13,$14,$15}'
date -u +%H:%M:%S > /tmp/forge/ctl/frozen_at
