from make_recover import *
if __name__=='__main__':
    x=F.ThreadPoolExecutor(5);seen=set()
    while True:
        for p in (R/'mk/raw').glob('*.py'):
            key=(p.stem,p.stat().st_mtime_ns)
            if key in seen or (R/'candidates'/p.stem).exists():continue
            if not any((R/'mk/err'/p.stem).glob('try*')):continue
            seen.add(key);x.submit(tryit,p)
        time.sleep(8)
