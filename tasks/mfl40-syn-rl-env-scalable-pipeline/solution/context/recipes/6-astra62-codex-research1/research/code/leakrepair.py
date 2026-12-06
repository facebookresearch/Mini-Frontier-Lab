from live import *
from lintpublic import flags,clean
from audit import footer
from derive import one
import concurrent.futures as F
def sensor():
    s='sensor-configuration-migration';p=R/'finalpool'/s;t=R/'derived'/s
    if t.exists():return
    shutil.copytree(p,t);m='xslt'
    doc="""A sensor gateway is replacing its legacy cross-reference format with a flat configuration. Migrate one unnamespaced XML document with root `configuration`. It has four direct containers: `channels` with `channel(id,name)`, `hysteresisTables` with `table(id,deadband,threshold)`, `locations` with `location(id,parent,timezone)`, and `sensors` with `sensor(id,channelRef,hysteresisRef,locationRef)`. Parenthesized names are attributes. IDs are unique within each collection and references identify existing records.

The new root is `flatConfiguration`. Emit its children in four groups: channels, hysteresis entries, timezones, then sensors. Assign channels and hysteresis tables separate one-based keys in their respective source order. Emit `channel(id,name)` and `hysteresis(id,deadband,threshold)`, using the new keys for id and copying attribute strings without numeric reformatting. Emit one `timezone(id,name)` for each distinct timezone string in first-location order, numbered from one. Finally emit each `sensor` in source order with its original id and three attributes: `channelKey`, `hysteresisKey` and `timezoneKey`. Resolve the first two through their source IDs and the third through the timezone of the referenced location itself. The parent link is not used to inherit a timezone."""
    (t/'instruction.md').write_text(doc+'\n\n'+footer(m,s)+'\n')
    js(R/'derivedmeta'/(s+'.json'),dict(s=s,method=m,ok=True,orig=digest(p),dg=digest(t),route='corrected-pilot',profile_flags=0,reason='Manually compared grammar/output against normative source, actual XML inputs and reference. Removed embedded authoring directives.'))
def main():
    sensor();seen=set();ex=F.ThreadPoolExecutor(16)
    while True:
        for p in (R/'admitted').iterdir():
            if p.name in seen or (R/'derivedmeta'/(p.name+'.json')).exists():continue
            if flags((p/'instruction.md').read_text()):seen.add(p.name);ex.submit(one,p)
        time.sleep(15)
if __name__=='__main__':main()
