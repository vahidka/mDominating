"""Independent audit of fixed-area, range-paired dataset v4."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from generate_dataset import adjacency

def validate(root):
    rows=list(csv.DictReader((root/'manifest.csv').open(encoding='utf-8')))
    assert len(rows)==500
    assert {p.stem for p in (root/'dataset').glob('*.npz')}=={r['sample_id'] for r in rows}
    count=0
    for n in [50,100,150,200,250]:
        for rep in range(1,5):
            initial=None;directions=None;fixed_side=None
            for v in [1,5,10,15,20]:
                previous_edges=None;base=None
                for r in [20,40,60,80,100]:
                    name=f'n{n:03d}_r{r:03d}_v{v:02d}_rep{rep}'
                    row=next(x for x in rows if x['sample_id']==name)
                    path=root/row['path']
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
                    with np.load(path) as z:
                        p=z['positions'];vel=z['velocities'];side=float(z['box_side_m'])
                        assert p.shape==vel.shape==(301,n,3)
                        assert np.isfinite(p).all() and np.isfinite(vel).all()
                        assert (p>=0).all() and (p<=side+1e-4).all()
                        assert np.allclose(np.linalg.norm(vel,axis=2),v,rtol=1e-5)
                        if fixed_side is None:fixed_side=side
                        assert side==fixed_side
                        if base is None:base=(p.copy(),vel.copy())
                        else:assert np.array_equal(p,base[0]) and np.array_equal(vel,base[1])
                        if initial is None:initial=p[0].copy();directions=z['initial_directions'].copy()
                        assert np.array_equal(p[0],initial) and np.array_equal(z['initial_directions'],directions)
                        degrees=np.array([adjacency(frame,r).sum(axis=1) for frame in p])
                        edges=degrees.sum(axis=1)//2
                        assert np.array_equal(z['edge_counts'],edges)
                        assert np.array_equal(z['max_degree'],degrees.max(axis=1))
                        assert np.allclose(z['mean_degree'],degrees.mean(axis=1))
                        if previous_edges is not None:assert (edges>=previous_edges).all()
                        previous_edges=edges
                        if r==60:assert 5<=degrees[0].mean()<=10 and 5<=degrees.mean()<=10
                    count+=301
            print(f'Validated n={n} rep={rep}',flush=True)
    (root/'validation_report.json').write_text(json.dumps(dict(status='passed',schema_version=4,samples=500,snapshots=count,range_pairing=True,speed_pairing=True,reference_density=True),indent=2),encoding='utf-8')
    print(f'PASS {count} snapshots',flush=True)
if __name__=='__main__':validate(Path(__file__).resolve().parent)
