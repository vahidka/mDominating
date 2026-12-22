import csv,json,hashlib,statistics
from pathlib import Path
from time import perf_counter
import numpy as np
from generate_dataset import adjacency
from run_degree_backoff import run
ROOT=Path(__file__).resolve().parent

def audit(path):
    d=json.loads(path.read_text());c=d['config'];n=c['n'];m=c['coverage_target_k'];r=c['r_m']
    with np.load(ROOT/'dataset'/(path.stem+'.npz')) as z:pos=z['positions']
    rng=np.random.default_rng(20261018+d['summary'][0]['replicate'])
    roles=np.zeros(n,bool);prev_graph=adjacency(pos[0],r);total=0
    for t,row in enumerate(d['timeseries']):
        tx=0
        if t==0: tx=6*n
        elif t%5==0:
            graph=adjacency(pos[t],r)
            waits=.12/(prev_graph.sum(axis=1)+1)+rng.uniform(0,.001,size=n)
            selected=np.zeros(n,bool)
            for i in np.argsort(waits):
                known=selected & (waits+.001<=waits[i])
                if np.count_nonzero(graph[i] & known)<m: selected[i]=True
            tx=6*n+5*int(np.count_nonzero(selected | (roles & ~selected)))
            assert row['joins']==int(np.count_nonzero(selected & ~roles))
            assert row['leaves']==int(np.count_nonzero(roles & ~selected))
            roles=selected;prev_graph=graph
            assert np.all(roles | ((graph @ roles.astype(np.int32))>=m))
            assert row['selection_duration_s']<.122
        found=np.zeros(n,bool)
        if row['ds_nodes']:found[list(map(int,row['ds_nodes'].split(',')))]=True
        assert np.array_equal(found,roles),(path.name,t)
        graph=adjacency(pos[t],r);covered=roles | ((graph @ roles.astype(np.int32))>0)
        assert np.isclose(row['coverage_fraction'],covered.mean())
        assert row['full_coverage']==int(covered.all())
        total+=tx
        assert row['bytes_sent']==tx and row['cumulative_bytes']==total
    assert total==d['summary'][0]['total_transmitted_bytes']
    d['validation']['independent_replay']='passed; independent delayed-receipt oracle, 301 physical coverage samples, per-period m-domination, byte counts and membership transitions'
    path.write_text(json.dumps(d,separators=(',',':'),allow_nan=False),encoding='utf-8')

if __name__=='__main__':
    rows=[x for x in csv.DictReader((ROOT/'manifest.csv').open()) if int(x['n']) in [50,150,250] and int(x['r_m']) in [20,60,100] and int(x['v_m_s']) in [1,10,20] and int(x['replicate']) in [1,2]]
    assert len(rows)==54
    start=perf_counter()
    for m in [1,2]:
        for j,x in enumerate(rows,1):
            n,r,v,rep=map(int,[x['n'],x['r_m'],x['v_m_s'],x['replicate']])
            target=ROOT/'degree_backoff_pilot'/f'm{m}'/(x['sample_id']+'.json')
            if not target.exists():run(ROOT,n,r,v,replicate=rep,k=m)
            audit(target)
            if j%9==0:print(f'm={m}: {j}/54 completed and independently audited, elapsed={perf_counter()-start:.1f}s',flush=True)
    folders={
      'Current m=1':ROOT/'current_results'/'m1',
      'Backoff m=1':ROOT/'degree_backoff_pilot'/'m1',
      'Current m=2':ROOT/'current_results'/'m2',
      'Backoff m=2':ROOT/'degree_backoff_pilot'/'m2',
      'YenChen':ROOT/'baseline_results'/'YenChen',
      'KW':ROOT/'pilot_fast_results'/'KW',
      'KM':ROOT/'stabilizing_results'/'KM',
      'Turau':ROOT/'stabilizing_results'/'Turau'}
    print('COMPARISON: 54 identical trajectories, time averages t=5..299, bytes t=0..300.',flush=True)
    for name,folder in folders.items():
        data=[json.loads((folder/(x['sample_id']+'.json')).read_text()) for x in rows]
        ds=statistics.mean(statistics.mean(z['ds_size'] for z in d['timeseries'][5:300]) for d in data)
        cov=100*statistics.mean(statistics.mean(z['coverage_fraction'] for z in d['timeseries'][5:300]) for d in data)
        byte=statistics.mean(d['summary'][0]['total_transmitted_bytes'] for d in data)
        print(f'{name}: DS={ds:.3f}; coverage={cov:.3f}%; bytes={byte:.2f}',flush=True)
        if name.startswith('Backoff'):
            duration=max(z['selection_duration_s'] for d in data for z in d['timeseries'])
            print(f'  maximum modeled epoch completion={1000*duration:.3f} ms',flush=True)