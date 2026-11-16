"""Verify the documented SHA-256 inventories from a checkout or its data archive."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifests = [root / 'MANIFEST.json']
extended = root / 'EXTENDED_DATA_MANIFEST.tsv'
if extended.is_file():
    manifests.append(extended)

seen = set()
for manifest in manifests:
    if manifest.suffix == '.json':
        entries = json.loads(manifest.read_text())
    else:
        with manifest.open(newline='') as file:
            entries = list(csv.DictReader(file, delimiter='\t'))
    for row in entries:
        name = row['path']
        assert name not in seen, f'Duplicate manifest entry: {name}'
        seen.add(name)
        path = root / name
        assert path.resolve().is_relative_to(root), name
        assert path.is_file(), f'Missing: {name}'
        assert path.stat().st_size == int(row['bytes']), f'Size mismatch: {name}'
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(block)
        assert digest.hexdigest() == row['sha256'], f'Hash mismatch: {name}'
    print(f'Verified {len(entries)} files against {manifest.name}.')
