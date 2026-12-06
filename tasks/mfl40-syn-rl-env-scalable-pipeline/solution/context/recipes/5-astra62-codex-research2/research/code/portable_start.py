"""Source-only worker runtime used in the deployment appliance."""
import os,sys
name=sys.argv.pop(1)
sys.argv[0]=name
with open(name,'rb') as f:
    code=compile(f.read(),name,'exec')
def policy(event,args):
    if event in {'subprocess.Popen','os.exec','os.posix_spawn','os.system','os.fork','os.forkpty','ctypes.dlopen','ctypes.dlsym'}:
        raise RuntimeError('operation unavailable on the source-only worker: '+event)
sys.addaudithook(policy)
exec(code,{'__name__':'__main__','__file__':name,'__package__':None,'__builtins__':__builtins__})
