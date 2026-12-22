"""Complete corrected-timing KW/MinID runs without overwriting prior samples."""
import argparse,csv,time,hashlib,json
from pathlib import Path
from run_baselines_fast import simulate
root=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--algorithm',choices=['KW','MinID'],required=True);args=ap.parse_args()
rows=list(csv.DictReader((root/'manifest.csv').open(encoding='utf-8')))
rows.sort(key=lambda x:(int(x['n']),int(x['r_m']),int(x['v_m_s']),int(x['replicate'])),reverse=True)
start=time.perf_counter()
for i,row in enumerate(rows,1):
    target=root/'pilot_fast_results'/args.algorithm/(row['sample_id']+'.json')
    if target.exists():
        saved=json.loads(target.read_text())
        assert saved['config']['schedule_sha256']==hashlib.sha256((root/'baselines_fast.py').read_bytes()).hexdigest()
    simulate(root,row,args.algorithm)
    if i%25==0 or i==len(rows):print(f'{args.algorithm}: {i}/{len(rows)} samples ready; elapsed={time.perf_counter()-start:.1f}s',flush=True)
