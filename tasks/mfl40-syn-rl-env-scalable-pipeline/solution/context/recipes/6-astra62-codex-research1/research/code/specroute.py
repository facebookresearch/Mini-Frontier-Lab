import hashlib
def direct(s,m):return m in ('irsql','irjq','flowxml','levels','pareto','sed','printps','make') and hashlib.blake2b(s.encode(),digest_size=1).digest()[0]%2==0
