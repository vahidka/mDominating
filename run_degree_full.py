"""Run MA-DS with exactly one JSON result file per network."""
import argparse, csv, hashlib, json, platform, sys
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from generate_dataset import adjacency
from dmds_degree_backoff import DegreeBackoffModel as RebuildModel


def episodes(covered, sample_id):
    result=[]
    for u in range(covered.shape[1]):
        start=None
        for t in range(len(covered)):
            if not covered[t,u] and start is None: start=t
            elif covered[t,u] and start is not None:
                result.append(dict(sample_id=sample_id,node=u,start_s=start,end_s=t,
                    duration_s=t-start,initialization=start==0,right_censored=False))
                start=None
        if start is not None:
            result.append(dict(sample_id=sample_id,node=u,start_s=start,end_s=None,
                duration_s=300-start,initialization=start==0,right_censored=True))
    return result

def write_csv(path, records):
    if not records: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def run(root,n=50,r=20,v=1,workers=1,replicate=1,k=2):
    out=root/'degree_backoff_results'/f'm{k}'
    out.mkdir(parents=True,exist_ok=True)
    summaries=[];series=[];all_episodes=[];node_rows=[]
    with (root/'manifest.csv').open(encoding='utf-8') as f:
        replicates=sorted(int(x['replicate']) for x in csv.DictReader(f) if int(x['n'])==n and int(x['r_m'])==r and int(x['v_m_s'])==v)
    if replicate not in replicates: raise ValueError('Requested replicate missing from manifest')
    replicates=[replicate]
    target=out/f'n{n:03d}_r{r:03d}_v{v:02d}_rep{replicate}.json'
    if target.exists(): raise FileExistsError('Refusing to overwrite an existing result: '+str(target))
    for rep in replicates:
        sample=f'n{n:03d}_r{r:03d}_v{v:02d}_rep{rep}'
        start_wall=perf_counter()
        with np.load(root/'dataset'/(sample+'.npz'),allow_pickle=False) as z:
            positions=z['positions'].astype(np.float64);velocities=z['velocities'].astype(np.float64)
        model=RebuildModel(n,r,seed=20261018+rep,timer=5.0,spec=dict(k=k,order='random'))
        algorithm_s=0.;algorithm_cpu_s=0.;graph_s=0.;byte_total=0; joins=0;leaves=0
        cov=[];roles=[];round_rows=[]
        for t in range(301):
            tic=perf_counter();a=adjacency(positions[t],r);graph_s+=perf_counter()-tic
            before=np.array([node.role for node in model.nodes],dtype=bool)
            pre=before | (np.any(a[:,before],axis=1) if before.any() else np.zeros(n,dtype=bool))
            tic=perf_counter();cpu_start=process_time()
            if t==0:
                tx=model.initialize(positions[t],velocities[t],a);j=l=0
            elif t%5==0:
                tx,j,l=model.step(positions[t],velocities[t],a)
            else:
                tx=j=l=0
            elapsed=perf_counter()-tic;cpu_elapsed=process_time()-cpu_start;algorithm_s+=elapsed;algorithm_cpu_s+=cpu_elapsed;byte_total+=tx;joins+=j;leaves+=l
            ds=np.array([node.role for node in model.nodes],dtype=bool)
            covered=ds | (np.any(a[:,ds],axis=1) if ds.any() else np.zeros(n,dtype=bool))
            cov.append(covered);roles.append(ds)
            row=dict(sample_id=sample,replicate=rep,time_s=t,ds_size=int(ds.sum()),
                coverage_fraction=float(covered.mean()),full_coverage=int(covered.all()),
                pre_event_coverage_fraction=float(pre.mean()),bytes_sent=tx,cumulative_bytes=byte_total,
                joins=j,leaves=l,event_compute_ms=elapsed*1000,event_cpu_ms=cpu_elapsed*1000,uncovered_nodes=list(map(int,np.flatnonzero(~covered))),ds_nodes=','.join(map(str,np.flatnonzero(ds))))
            row['selection_duration_s']=model.last_duration_s if t and t%5==0 else 0.; row['max_wait_s']=model.last_max_wait_s if t and t%5==0 else 0.
            round_rows.append(row)
        cov=np.array(cov);roles=np.array(roles)
        eps=episodes(cov,sample);all_episodes+=eps
        complete=[e['duration_s'] for e in eps if not e['initialization'] and not e['right_censored']]
        observed=[e['duration_s'] for e in eps if not e['initialization']]
        full=np.flatnonzero(cov.all(axis=1))
        summary=dict(sample_id=sample,replicate=rep,mean_ds_size=float(roles[:-1].sum(axis=1).mean()),
            final_ds_size=int(roles[-1].sum()),mean_coverage_fraction=float(cov[:-1].mean()),
            full_coverage_fraction=float(cov[:-1].all(axis=1).mean()),
            mean_completed_maintenance_outage_s=float(np.mean(complete)) if complete else None,
            max_observed_maintenance_outage_s=max(observed) if observed else 0,
            completed_maintenance_outages=len(complete),
            censored_maintenance_outages=sum(not e['initialization'] and e['right_censored'] for e in eps),
            total_uncovered_node_seconds=int((~cov[:-1]).sum()),
            total_transmitted_bytes=byte_total,total_joins=joins,total_leaves=leaves,
            membership_changes=joins+leaves,first_full_coverage_s=int(full[0]) if len(full) else None,
            algorithm_compute_s=algorithm_s,algorithm_cpu_s=algorithm_cpu_s,graph_construction_s=graph_s,
            run_wall_s=perf_counter()-start_wall)
        summaries.append(summary);series+=round_rows
        for u in range(n):
            own=[e for e in eps if e['node']==u and not e['initialization']]
            durations=[e['duration_s'] for e in own if not e['right_censored']]
            node_rows.append(dict(sample_id=sample,node=u,ds_time_s=int(roles[:-1,u].sum()),
                uncovered_time_s=int((~cov[:-1,u]).sum()),maintenance_outages=len(own),
                mean_completed_outage_s=float(np.mean(durations)) if durations else None,
                max_observed_outage_s=max([e['duration_s'] for e in own],default=0)))
        assert 0<=summary['mean_coverage_fraction']<=1
        assert joins-leaves==summary['final_ds_size']
        assert sum(x['bytes_sent'] for x in round_rows)==byte_total
    config=dict(algorithm=f"DmDS-degree-backoff-m{k}",n=n,r_m=r,v_m_s=v,
        replicates=1,timer_s=5,duration_s=300,coverage_target_k=k,
        selection_rule="reset roles and coverage each epoch; wait W/(observed degree+1)+U[0,tau); decide using current-epoch Select receipts",
        scheduling="finite-delay event queue inside each epoch; send ordinary Hello at epoch start; receipts before equal-time decision; completed-epoch snapshots assigned to boundary for comparison; topology frozen during selection window",tau_s=0.001,W_s=0.12,jitter_s=0.001,
        delivery="reliable local broadcast, fixed 1 ms packet delay, no contention/loss; adjacency used only for delivery",
        physical_links="no omniscient neighbor pruning; expire only records whose sender was not heard in completed interval",
        encoding="little endian <BI? Hello: type 1B, sender 4B, role 1B = 6 bytes; <BI Select/Leave = 5 bytes",
        bytes="actual packed application byte length; broadcast once; startup and terminal t=300 included; no IP/MAC headers",
        prediction="none; epoch physical motion frozen only during sub-122-ms selection, then boundary trajectory replay resumes",observation="means use left endpoints t=0..299; terminal t=300 separately reported",
        runtime="perf_counter and process_time around protocol processing only; graph and metrics excluded",
        parallel_workers=workers,input_sha256=hashlib.sha256((root/'dataset'/(sample+'.npz')).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((root/'dmds_degree_backoff.py').read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=sys.version,platform=platform.platform())
    result=dict(config=config,summary=summaries,timeseries=series,outages=all_episodes,nodes=node_rows)

    assert len(summaries)==1, 'One sample per configuration required'
    assert len(series)==301 and len(node_rows)==n
    assert summary['total_uncovered_node_seconds']==sum(e['duration_s'] for e in all_episodes)
    assert np.isclose(summary['mean_ds_size'],np.mean([x['ds_size'] for x in series[:-1]]))
    assert np.isclose(summary['mean_coverage_fraction'],np.mean([x['coverage_fraction'] for x in series[:-1]]))
    result['validation']={'status':'passed','snapshots':301,'summary_reconciled':True,'membership_balance':True,'outage_durations_reconciled':True}
    (out/(sample+'.json')).write_text(json.dumps(result,separators=(',',':'),allow_nan=False),encoding='utf-8')
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=50);ap.add_argument('--r',type=int,default=20);ap.add_argument('--v',type=int,default=1)
    ap.add_argument('--k',type=int,choices=[1,2,3],default=2);ap.add_argument('--all',action='store_true');ap.add_argument('--replicates',type=int,nargs='+',default=[1,2,3,4]);ap.add_argument('--timing-workers',type=int,default=1)
    args=ap.parse_args();root=Path(__file__).resolve().parent;k=args.k
    # No outputs are created for progress/provenance checks; existing files are read only.
    preserved={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'degree_backoff_results'/f'm{k}').glob('*_rep1.json')}
    with (root/'manifest.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if args.all:
        tasks=sorted([(int(x['n']),int(x['r_m']),int(x['v_m_s']),int(x['replicate'])) for x in rows if int(x['replicate']) in args.replicates],reverse=True)
    else:tasks=[(args.n,args.r,args.v,rep) for rep in args.replicates]
    if not tasks:raise ValueError('No requested samples')
    start=perf_counter()
    for i,(n,r,v,rep) in enumerate(tasks,1):
        target=root/'degree_backoff_results'/f'm{k}'/f'n{n:03d}_r{r:03d}_v{v:02d}_rep{rep}.json'
        if target.exists():
            saved=json.loads(target.read_text(encoding='utf-8'))
            assert saved['config']['input_sha256']==hashlib.sha256((root/'dataset'/(target.stem+'.npz')).read_bytes()).hexdigest()
            assert saved['config']['protocol_sha256']==hashlib.sha256((root/'dmds_degree_backoff.py').read_bytes()).hexdigest()
            print(f'Skipped existing {target.stem}',flush=True)
            continue
        result=run(root,n,r,v,args.timing_workers,rep,k=k)
        print(f"Completed {i}/{len(tasks)} {result['sample_id']}; mean DS={result['mean_ds_size']:.2f}, coverage={result['mean_coverage_fraction']:.4f}",flush=True)
    for path,digest in preserved.items():assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    print(f'Finished replicates {args.replicates} in {perf_counter()-start:.1f} wall seconds; {len(preserved)} rep1 results unchanged.',flush=True)
