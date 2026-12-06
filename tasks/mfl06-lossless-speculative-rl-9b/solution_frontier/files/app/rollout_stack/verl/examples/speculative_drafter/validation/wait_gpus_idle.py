"""Check the complete eight-GPU node before timing; allow workers to tear down."""
import argparse,json,subprocess,time
def query(name,fmt):
    return subprocess.check_output(["nvidia-smi",name,"--format="+fmt],text=True).strip()
def main():
    p=argparse.ArgumentParser();p.add_argument("--timeout",type=float,default=45.);a=p.parse_args()
    start=time.monotonic();good=0
    while True:
        apps=query("--query-compute-apps=pid","csv,noheader")
        memory=[int(v) for v in query("--query-gpu=memory.used","csv,noheader,nounits").splitlines()]
        if not apps and len(memory)==8 and max(memory)<2048:good+=1
        else:good=0
        if good>=2:
            print(json.dumps(dict(idle_devices=len(memory),memory_mib=memory)),flush=True);return
        if time.monotonic()-start>a.timeout:raise SystemExit(f"node not idle: {memory}, processes: {apps}")
        time.sleep(1)
if __name__=="__main__":main()
