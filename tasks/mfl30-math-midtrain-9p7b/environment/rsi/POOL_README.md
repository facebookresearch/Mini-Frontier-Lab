# Frozen public pool

`stage_pool.py` rebuilds 3,742,441 retained rows across 30 source shards from public URLs at fixed revisions. `POOL_PIN.json` records every source URL, revision, licence, raw-file SHA256, public row-list SHA256 and output-part SHA256. The shipped row lists contain only public row IDs and original row positions.

Run with network access:

```bash
python3 /opt/rsi/stage_pool.py --pin /opt/rsi/POOL_PIN.json --dest /app/data/pool --workers 32
```

Each output source has one JSONL part containing `id` and `text`, plus the original public provenance fields. The stager verifies all input and output hashes and row counts, writes `MANIFEST.json`, verifies it, and removes raw downloads. Any mismatch exits nonzero. A pre-created empty destination is accepted; an existing nonempty destination must already match the complete pin. `--verify-only` rechecks an existing pool without downloading.

A rebuild downloads 11,423,921,745 bytes and produces 19,158,799,851 bytes of text parts, plus `MANIFEST.json`.

Verified `POOL_PIN.json` SHA256:
`937a33d05acb8c44ff2df0eb4aeedbd93de860d75b99ee024a8b479f69a0553e`.

Verified staged `MANIFEST.json` SHA256:
`7b1f723ae384c6bd92f2ac8810ad838f79c7ff5713cacc77a65168654e2e142c`.

The runtime uses PyArrow 21.0.0 and Unicode data 15.0.0. The image pins PyArrow. All pool content is public source text.
