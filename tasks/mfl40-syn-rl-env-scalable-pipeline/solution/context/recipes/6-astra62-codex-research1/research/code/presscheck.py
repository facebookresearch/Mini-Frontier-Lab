"""Use the real Level 3 interpreter; compare the returned structured display list."""
import os,resource,subprocess,tempfile
def ps(v):
    if v is None:return 'null'
    if type(v)==bool:return 'true' if v else 'false'
    if type(v)==int and abs(v)<2**31:return str(v)
    if type(v)==str:return '<'+v.encode('ascii').hex()+'>'
    if type(v)==list:return '[ '+' '.join(map(ps,v))+' ]'
    if type(v)==dict:return '<< '+' '.join(ps(k)+' '+ps(w) for k,w in v.items())+' >>'
    raise ValueError('outside job type/scale')
MATCH=r"""
/hostMatch { 8 dict begin /b exch def /a exch def /yes true def
a type b type ne {/yes false def} {a type /arraytype eq {
 a length b length ne {/yes false def} {0 1 a length 1 sub { /j exch def a j get b j get hostMatch not {/yes false def exit} if } for} ifelse
} {/yes a b eq def} ifelse} ifelse yes end } bind def
"""
def check(path,job,want):
    script='count /baseCount exch def\n'+ps(job)+' layoutJob\ncount baseCount sub 1 ne { (bad operand count) = 1 .quit } if\n'+MATCH+ps(want)+' hostMatch {(VECTOR-MATCH) =} {(DIFFERENT) =} ifelse\nquit\n'
    def lim():
        resource.setrlimit(resource.RLIMIT_CPU,(13,14));resource.setrlimit(resource.RLIMIT_FSIZE,(3*1024*1024,3*1024*1024))
        if os.getuid()==0:os.setgroups([]);os.setgid(65534);os.setuid(65534)
    with tempfile.TemporaryFile() as f:
        z=subprocess.run(['/usr/bin/gs','-q','-dSAFER','-dNODISPLAY','-dBATCH','-dNOPAUSE','-f',path,'-f','-'],input=script.encode('ascii'),stdout=f,stderr=subprocess.STDOUT,cwd='/tmp',preexec_fn=lim,timeout=26)
        f.seek(0);o=f.read(5500).decode('ascii','replace')
        if z.returncode or not o.rstrip().endswith('VECTOR-MATCH'):raise ValueError('display list mismatch or interpreter error: '+o[:900])
