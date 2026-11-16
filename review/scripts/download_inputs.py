"""Retrieve publicly identified scPerturb inputs; preserve and verify file checksums."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib, json, urllib.request, time

ROOT=Path(__file__).resolve().parents[1]
record=json.loads((ROOT.parent/'reference_data/public/scperturb_record.json').read_text())
names=['NormanWeissman2019_filtered.h5ad','TianKampmann2021_CRISPRa.h5ad',
       'ReplogleWeissman2022_rpe1.h5ad']

def digest(path,kind):
    h=hashlib.new(kind)
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def fetch(item):
    name=item['key']; target=ROOT/'data'/name
    log={'name':name,'url':item['links']['self'],'expected_bytes':item['size'],
         'expected_checksum':item['checksum'],'started_utc':datetime.now(timezone.utc).isoformat()}
    algorithm,expected=item['checksum'].split(':')
    try:
        if target.exists():
            assert target.stat().st_size==item['size'] and digest(target,algorithm)==expected
            log['reused_verified']=True
        else:
            partial=target.with_suffix('.h5ad.partial')
            request=urllib.request.Request(item['links']['self'],headers={'User-Agent':'scientific-reference-reanalysis/1.0'})
            with urllib.request.urlopen(request,timeout=90) as response, partial.open('wb') as out:
                size=0
                for block in iter(lambda:response.read(4*1024*1024),b''):
                    size+=len(block)
                    if size>item['size']+1024:raise ValueError('download exceeds declared file size')
                    out.write(block)
            assert partial.stat().st_size==item['size'],'incomplete download'
            assert digest(partial,algorithm)==expected,'source checksum mismatch'
            partial.replace(target)
        log.update(status='verified',bytes=target.stat().st_size,sha256=digest(target,'sha256'))
    except Exception as error:log.update(status='failed',error=repr(error))
    log['finished_utc']=datetime.now(timezone.utc).isoformat()
    (ROOT/'evidence'/f'{name}.retrieval.json').write_text(json.dumps(log,indent=2)+'\n')
    print(json.dumps(log),flush=True)

if __name__=='__main__':
    (ROOT/'data').mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,[x for x in record['files'] if x['key'] in names]))
