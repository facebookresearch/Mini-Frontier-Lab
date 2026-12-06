import hashlib
def digest(t):
    h=hashlib.sha256()
    for x in sorted(t.rglob('*')):
        if x.is_file():h.update(str(x.relative_to(t)).encode());h.update(x.read_bytes())
    return h.hexdigest()
