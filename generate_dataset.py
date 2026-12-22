"""Generate paired 3-D mobile random geometric graphs. See README_TR.md."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components

N_VALUES = [50, 100, 150, 200, 250]
R_VALUES = [20, 40, 60, 80, 100]
V_VALUES = [1, 5, 10, 15, 20]
REPLICATES = 4
SEED = 20261028
DURATION = 300
DT = 1

def adjacency(positions, radius):
    """Undirected edges use Euclidean distance <= r, excluding self edges."""
    result = squareform(pdist(positions, metric='sqeuclidean')) <= radius * radius
    np.fill_diagonal(result, False)
    return result

def graph_stats(positions, radius):
    a = adjacency(positions, radius)
    count, labels = connected_components(a, directed=False)
    return int(count), int(np.count_nonzero(a) // 2), float(np.max(np.bincount(labels)) / len(positions))

def trajectory(start, directions, speed, side):
    times = np.arange(0, DURATION + DT, DT, dtype=np.float64)
    unfolded = start[None, :, :] + times[:, None, None] * directions[None, :, :] * speed
    phase = np.mod(unfolded, 2 * side)
    positions = np.where(phase <= side, phase, 2 * side - phase)
    signs = np.where(phase < side, 1.0, -1.0)
    velocity = directions[None, :, :] * speed * signs
    return times, positions, velocity

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()



def side_length(n,r=60):
    # Finite-cube distance CDF, calibrated at r=60 only.
    lo,hi=0.,1.
    for _ in range(60):
        q=(lo+hi)/2
        prob=4*np.pi*q**3/3-3*np.pi*q**4/2+8*q**5/5-q**6/6
        if prob<7.5/(n-1):lo=q
        else:hi=q
    return 60/((lo+hi)/2)

def generate(root):
    root=Path(root);data=root/'dataset';data.mkdir(exist_ok=True)
    if list(data.glob('*.npz')):raise RuntimeError('Dataset must be empty before generation')
    rows=[]
    for n in N_VALUES:
        side=side_length(n)
        for rep in range(1,5):
            rng=np.random.default_rng(np.random.SeedSequence([SEED,n,rep]))
            for attempt in range(1,1001):
                start=rng.uniform(0,side,(n,3))
                directions=rng.normal(size=(n,3));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
                motions=[]
                for speed in V_VALUES:
                    times,pos,vel=trajectory(start,directions,speed,side)
                    pos=pos.astype(np.float32);vel=vel.astype(np.float32)
                    mean=float(np.mean([adjacency(frame,60).sum()/n for frame in pos]))
                    motions.append((speed,times,pos,vel,mean))
                if all(5<=m[4]<=10 for m in motions) and 5<=adjacency(start,60).sum()/n<=10:break
            else:raise RuntimeError('Unable to calibrate reference density')
            for speed,times,pos,vel,mean in motions:
                for r in R_VALUES:
                    stats=[]
                    for frame in pos:
                        a=adjacency(frame,r);deg=a.sum(axis=1)
                        count,labels=connected_components(a,directed=False)
                        stats.append((count,int(deg.sum()//2),float(np.bincount(labels).max()/n),int(deg.max()),float(deg.mean())))
                    st=np.array(stats);sample=f'n{n:03d}_r{r:03d}_v{speed:02d}_rep{rep}';path=data/(sample+'.npz')
                    np.savez_compressed(path,positions=pos,velocities=vel,initial_directions=directions,times=times,node_ids=np.arange(n,dtype=np.int32),n=np.int32(n),communication_range_m=np.float64(r),speed_m_s=np.float64(speed),box_side_m=np.float64(side),components=st[:,0].astype(np.int16),edge_counts=st[:,1].astype(np.int32),largest_component_fraction=st[:,2].astype(np.float32),max_degree=st[:,3].astype(np.int16),mean_degree=st[:,4])
                    rows.append(dict(sample_id=sample,pair_id=f'n{n:03d}_rep{rep}',n=n,r_m=r,v_m_s=speed,replicate=rep,box_side_m=side,duration_s=300,dt_s=1,snapshots=301,rejection_attempts=attempt,initial_mean_degree=st[0,4],mean_degree_time_average=st[:,4].mean(),max_degree_all_snapshots=int(st[:,3].max()),path=path.relative_to(root).as_posix(),sha256=sha256(path)))
            print(f'Generated {len(rows)}/500 n={n} rep={rep} side={side:.2f}',flush=True)
    rows.sort(key=lambda x:(x['n'],x['r_m'],x['v_m_s'],x['replicate']))
    with (root/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metadata=dict(schema_version=4,samples=500,n=N_VALUES,r_m=R_VALUES,v_m_s=V_VALUES,replicates=4,duration_s=300,dt_s=1,reference_range_m=60,target_mean_degree=7.5,reference_acceptance='initial mean and per-speed time-average mean in [5,10] at r=60; individual snapshots may vary',range_pairing='identical positions and velocities across all ranges',speed_pairing='identical starting positions and initial directions across speeds',box_side_by_n={str(n):side_length(n) for n in N_VALUES},degree_cap=None,connected_required=False,seed=SEED)
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (root/'dataset_summary.json').write_text(json.dumps({str(r):dict(mean_degree=float(np.mean([x['mean_degree_time_average'] for x in rows if x['r_m']==r])),max_degree=max(x['max_degree_all_snapshots'] for x in rows if x['r_m']==r)) for r in R_VALUES},indent=2),encoding='utf-8')
if __name__=='__main__':generate(Path(__file__).resolve().parent)
