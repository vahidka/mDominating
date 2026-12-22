"""Full manifest execution. Each finished result is checked by an independent oracle."""
import csv,json,hashlib
from pathlib import Path
from time import perf_counter
from run_degree_full import run
from run_degree_pilot import audit
ROOT=Path(__file__).resolve().parent

if __name__=='__main__':
    rows=list(csv.DictReader((ROOT/'manifest.csv').open()))
    assert len(rows)==500
    start=perf_counter()
    for m in [1,2]:
        for j,x in enumerate(rows,1):
            n,r,v,rep=map(int,[x['n'],x['r_m'],x['v_m_s'],x['replicate']])
            path=ROOT/'degree_backoff_results'/f'm{m}'/(x['sample_id']+'.json')
            if not path.exists():run(ROOT,n,r,v,replicate=rep,k=m)
            d=json.loads(path.read_text())
            assert d['config']['input_sha256']==x['sha256']
            assert d['config']['protocol_sha256']==hashlib.sha256((ROOT/'dmds_degree_backoff.py').read_bytes()).hexdigest()
            assert d['config']['runner_sha256']==hashlib.sha256((ROOT/'run_degree_full.py').read_bytes()).hexdigest()
            audit(path)
            if j%25==0 or j==1:print(f'm={m}: {j}/500 complete and audited; total={(m-1)*500+j}/1000; elapsed={perf_counter()-start:.1f}s',flush=True)
    print(f'FINISHED: 1000 runs, 301000 independently audited snapshots, elapsed={perf_counter()-start:.1f}s',flush=True)