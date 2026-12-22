"""Read-only independent audit of 1000 KM/Turau result datasets; writes no report."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from generate_dataset import adjacency
from stabilizing_baselines import MODELS,PACKET_BYTES

def validate(root,algorithms=None):
    algorithms=list(MODELS) if algorithms is None else algorithms
    with (root/'manifest.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    assert len(rows)==500
    samples={x['sample_id'] for x in rows}
    source_hash=hashlib.sha256((root/'stabilizing_baselines.py').read_bytes()).hexdigest()
    for name in algorithms:
        folder=root/'stabilizing_results'/name
        assert {p.stem for p in folder.glob('*.json')}==samples,name
        assert all(p.suffix=='.json' for p in folder.rglob('*') if p.is_file())
    frames=0;files=0
    for index,row in enumerate(rows,1):
        source=root/row['path'];assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256']
        n=int(row['n']);r=float(row['r_m'])
        with np.load(source,allow_pickle=False) as z:positions=z['positions']
        graphs=[adjacency(p,r) for p in positions]
        for name in algorithms:
            result=json.loads((root/'stabilizing_results'/name/(row['sample_id']+'.json')).read_text(encoding='utf-8'))
            config=result['config'];summary=result['summary'][0];series=result['timeseries']
            assert config['algorithm']==name and config['periodic_s']==5 and config['communication_round_s']==0
            assert config['input_sha256']==row['sha256'] and config['protocol_sha256']==source_hash
            assert summary['recomputations_started']==summary['recomputations_completed']==61
            assert summary['skipped_periodic_triggers']==0 and not summary['pending_recomputation_at_end']
            assert summary['total_state_moves']==sum(x['state_moves'] for x in series)
            assert summary['total_communication_rounds']==sum(x['communication_rounds'] for x in series)
            assert len(result['summary'])==1 and len(series)==301 and len(result['nodes'])==n
            covered=[];roles=[];types={};previous=np.zeros(n,bool);cumulative=0
            for t,record in enumerate(series):
                assert record['time_s']==t
                ds=np.zeros(n,bool)
                if record['ds_nodes']:ds[list(map(int,record['ds_nodes'].split(',')))]=True
                cov=ds|(graphs[t][:,ds].any(axis=1) if ds.any() else np.zeros(n,bool))
                assert int(ds.sum())==record['ds_size']
                assert np.isclose(cov.mean(),record['coverage_fraction'])
                assert int(cov.all())==record['full_coverage']
                if t%5==0:
                    assert cov.all() and record['boundary_validation']
                    # Every selected node has a private closed-neighborhood witness.
                    counts=graphs[t].astype(np.int32)@ds.astype(np.int32)+ds.astype(np.int32)
                    for u in np.flatnonzero(ds):
                        assert counts[u]==1 or np.any(graphs[t][u] & (counts==1))
                    if name=='KM':assert not graphs[t][ds][:,ds].any()
                    assert record['bytes_by_type'].get(name.lower()+'_hello',0)==n*PACKET_BYTES
                    assert record['bytes_by_type'].get(name.lower()+'_state',0)==record['state_moves']*PACKET_BYTES
                    assert sum(record['rules_executed'].values())==record['state_moves']
                else:
                    assert record['bytes_sent']==0 and record['communication_rounds']==0 and record['state_moves']==0
                    assert record['ds_nodes']==series[t-1]['ds_nodes']
                assert list(np.flatnonzero(~cov))==record['uncovered_nodes']
                assert record['joins']==int(np.sum(ds & ~previous))
                assert record['leaves']==int(np.sum(previous & ~ds))
                pre=previous|(graphs[t][:,previous].any(axis=1) if previous.any() else np.zeros(n,bool))
                assert np.isclose(pre.mean(),record['pre_event_coverage_fraction'])
                previous=ds.copy();cumulative+=record['bytes_sent']
                assert cumulative==record['cumulative_bytes']
                assert sum(record['bytes_by_type'].values())==record['bytes_sent']
                for kind,amount in record['bytes_by_type'].items():
                    assert kind in (name.lower()+'_hello',name.lower()+'_state') and amount%PACKET_BYTES==0
                    types[kind]=types.get(kind,0)+amount
                covered.append(cov);roles.append(ds);frames+=1
            covered=np.array(covered);roles=np.array(roles)
            assert np.isclose(summary['mean_ds_size'],roles[:-1].sum(axis=1).mean())
            assert np.isclose(summary['mean_coverage_fraction'],covered[:-1].mean())
            assert np.isclose(summary['full_coverage_fraction'],covered[:-1].all(axis=1).mean())
            assert summary['final_ds_size']==roles[-1].sum()
            assert summary['total_uncovered_node_seconds']==(~covered[:-1]).sum()
            assert summary['total_transmitted_bytes']==cumulative==sum(types.values())
            assert summary['total_transmitted_bytes_by_type']==types
            assert summary['total_joins']==sum(x['joins'] for x in series)
            assert summary['total_leaves']==sum(x['leaves'] for x in series)
            assert summary['total_joins']-summary['total_leaves']==summary['final_ds_size']
            assert summary['membership_changes']==summary['total_joins']+summary['total_leaves']
            assert np.isclose(summary['algorithm_compute_s'],sum(x['event_compute_ms'] for x in series)/1000)
            assert np.isclose(summary['algorithm_cpu_s'],sum(x['event_cpu_ms'] for x in series)/1000)
            full=np.flatnonzero(covered.all(axis=1));assert summary['first_full_coverage_s']==(int(full[0]) if len(full) else None)
            durations=[];observed=[];censored=0;expected_gaps=[]
            for u in range(n):
                item=result['nodes'][u];assert item['node']==u
                assert item['ds_time_s']==roles[:-1,u].sum()
                assert item['uncovered_time_s']==(~covered[:-1,u]).sum()
                mask=~covered[:,u]
                starts=np.flatnonzero(mask & np.r_[True,~mask[:-1]])
                ends=np.flatnonzero(~mask & np.r_[False,mask[:-1]])
                for start in starts:
                    end_values=ends[ends>start];end=int(end_values[0]) if len(end_values) else None
                    duration=(300 if end is None else end)-int(start)
                    expected_gaps.append((u,int(start),end,duration,start==0,end is None))
                    if start>0:
                        observed.append(duration)
                        if end is None:censored+=1
                        else:durations.append(duration)
            actual_gaps=[(g['node'],g['start_s'],g['end_s'],g['duration_s'],g['initialization'],g['right_censored']) for g in result['outages']]
            assert expected_gaps==actual_gaps
            assert sum(g[3] for g in expected_gaps)==summary['total_uncovered_node_seconds']
            assert summary['completed_maintenance_outages']==len(durations) and summary['censored_maintenance_outages']==censored
            assert summary['max_observed_maintenance_outage_s']==max(observed,default=0)
            if durations:assert np.isclose(summary['mean_completed_maintenance_outage_s'],np.mean(durations))
            else:assert summary['mean_completed_maintenance_outage_s'] is None
            assert sum(x['transmitted_bytes'] for x in result['nodes'])==cumulative
            files+=1
        if index%25==0:print(f'Validated {files}/{len(rows)*len(algorithms)} baseline files',flush=True)
    print(f'PASS: {files} baseline datasets; {frames} physical coverage snapshots; metric, packet-byte and outage audits passed; no report file written.',flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--algorithm',nargs='+',choices=list(MODELS));args=parser.parse_args()
    validate(Path(__file__).resolve().parent,args.algorithm or ["KM","Turau"])
