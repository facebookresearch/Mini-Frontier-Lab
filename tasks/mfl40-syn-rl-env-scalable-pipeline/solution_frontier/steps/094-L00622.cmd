for n in scanline-edge-span-clip kerning-pair-orthogonal-projection staggered-stitch-optimizer; do tail -5 /tmp/lab/err/$n.txt; done; cat /tmp/lab/logs/manual | tail -4 | cut -c1-160; wc -l /tmp/lab/logs/field; cd /tmp/lab && python3 - <<'PY'
import sample,collections
print(collections.Counter(b for l in sample.stats().values() for _,b in l))
PY