# Offline pool and public development data

`ASSET_MANIFEST.json` lists the ordered archive parts and every installed file.
Each part is at most 19,000,000 bytes. The build joins and hashes the parts,
checks the complete gzip archive, and verifies every extracted file against its
size and SHA256. It accepts only the listed regular files; links, duplicate
members and paths outside `pool/` or `dev/` fail.

Build-time installation:

```sh
python3 /tmp/assets/unpack.py \
  --manifest /tmp/assets/ASSET_MANIFEST.json \
  --parts-dir /tmp/assets --dest /opt/data
```

Pass `--manifest-sha256` with the package's recorded manifest hash when building.
The parts and temporary archive can be removed after installation. Keep a copy
of the manifest and helper outside `/opt/data` for the pre-clock check:

```sh
python3 /opt/rsi/unpack_data.py \
  --manifest /opt/rsi/DATA_ASSETS.json --dest /opt/data --verify-only
```

The pool includes the full supplied response rows and the precomputed 8K and
16K training/dev-NLL views. The public development set has 167 rows; its source
attribution and per-source licenses are in `dev/NOTICE.txt` and
`dev/SOURCES.json`. Source/model revisions, license scope, file sizes and hashes
are also retained in the manifest. The archive preserves the input files
without rewriting their data or metadata.

The archive uses sorted regular-file entries, a zero timestamp and fixed
permissions, ownership and gzip metadata. No download or network operation is
performed by the helper. No hidden evaluation data is included.
