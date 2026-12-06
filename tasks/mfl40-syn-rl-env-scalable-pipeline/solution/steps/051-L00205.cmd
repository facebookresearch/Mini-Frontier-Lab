cd /work/forge && cp /app/context/recipes/6-astra62-codex-research1/research/code/ir.prompt . && wc -c ir.prompt && python3 - <<'EOF'
s=open('/work/forge/presscheck.py').read()
s=s.replace("        if os.getuid()==0:os.setgroups([]);os.setgid(65534);os.setuid(65534)\n","")
open('/work/forge/presscheck.py','w').write(s)
EOF
cat > psbriefs.py <<'EOF'
import sys, json, re, concurrent.futures as F
from api import ask
AREAS = """bar chart rendering|stacked area timelines|Gantt schedule sheets|seating charts|warehouse shelf labels|shipping label layout|barcode-like stripe patterns|ruler and scale tick marks|gauge and dial faces|floor plan room outlines|circuit board pad layout|imposition of pages on press sheets|crop marks and registration marks|calendar month grids|sheet music staff layout|crossword grid drawing|chessboard position diagrams|seat map for aircraft cabins|garden bed planting plans|quilt block patterns|tile mosaics|bookshelf spine layout|envelope address windows|business card sheets|name badge sheets|ticket stubs with perforation marks|map legend boxes|contour-like terrace drawings|route strip maps|subway line diagrams|org chart boxes and connectors|flowchart node layout|tree diagrams|histogram with outlier whiskers|box-and-whisker plots|pie-less proportional bars|heatmap cell grids|dot plots|sparkline strips|table rules and cell shading|invoice form frames|checkbox form sheets|optical mark answer sheets|color swatch cards (gray ramps)|test pattern targets|font-less glyph block lettering|Braille dot cell layout|QR-less matrix placeholders|packaging dielines|box net unfoldings|sewing pattern pieces|laser cutting kerf layouts|plotter pen path ordering|engraving hatch fills|stencil bridges|cable harness diagrams|rack elevation drawings|pipe isometric symbols|electrical single-line diagrams|ladder logic rungs|timing diagrams for signals|waveform strips|spectrum bar displays|star charts|tide curves as polylines|elevation profiles|cross-section stratigraphy columns|well log tracks|bridge truss diagrams|scaffolding layouts|parking lot striping|sports field markings|running track lanes|swimming lane diagrams|board game boards|domino and dice faces|playing card pips|clock faces|thermometer scales|progress meters|battery level icons|signal strength icons|weather symbol strips|flag-like stripe layouts|heraldic field partitions|kanban board snapshots|sticky note walls|photo contact sheets|slide thumbnails grids|storyboard frames|comic panel gutters|newspaper column rules|magazine pull-quote boxes|footnote separators and margins|index tab cutouts|binder spine labels|CD/disc label rings|vinyl record label marks|coin-like token sheets|stamp sheet perforations|raffle ticket numbering blocks""".split('|')
SYS = "You propose print-layout engineering briefs: a policy turns one JSON job into an ordered list of vector marks (boxes, discs, strokes, filled polygons) with integer coordinates."
def one(area, n):
    user = f"""Layout area: {area}.
Propose {n} DIFFERENT briefs. Each: a JSON job (integer fields, lists of items, a few string enums) is turned into an ordered display list by integer arithmetic only (no floats, no trig): placement loops, wrapping, clipping to margins, alternation, stacking, priority ordering, reuse of earlier positions, overflow handling. Each brief needs a distinct core computation.
Return only JSON lines: {{"slug": "<3-4 lowercase hyphenated words>", "brief": "<70-110 words: job fields, geometry rules, ordering, edge cases>"}}"""
    try: txt, _, _ = ask(SYS, user, max_tokens=3000, temperature=0.9)
    except Exception: return []
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                d = json.loads(line)
                if re.fullmatch(r'[a-z0-9]+(-[a-z0-9]+){1,5}', d['slug']) and len(d['brief']) > 150: out.append((d['slug'], area, d['brief']))
            except Exception: pass
    return out
if __name__ == '__main__':
    n, outp = int(sys.argv[1]), sys.argv[2]
    with F.ThreadPoolExecutor(100) as ex: res = list(ex.map(lambda a: one(a, n), AREAS))
    seen = set(); k = 0
    with open(outp, 'w') as f:
        for r in res:
            for slug, area, brief in r:
                if slug in seen: continue
                seen.add(slug); k += 1; f.write(slug + '|' + area + '|' + brief.replace('\n', ' ') + '\n')
    print('briefs', k)
EOF
nohup python3 psbriefs.py 5 briefs/ps1.txt > logs/psbriefs1.log 2>&1 &
sleep 1; tail -1 logs/briefs2.log; python3 trajstat.py samp/s0/run