"""Run baseline simulations; one self-contained JSON per algorithm/sample."""
import argparse,csv,hashlib,json,platform,sys
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from generate_dataset import adjacency
from run_mads import episodes
from stabilizing_baselines import MODELS,PACKET_BYTES


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def simulate(root,row,algorithm):
    sample=row['sample_id'];n=int(row['n']);r=float(row['r_m']);rep=int(row['replicate'])
    target=root/'stabilizing_results'/algorithm/(sample+'.json')
    if target.exists():
        saved=json.loads(target.read_text(encoding='utf-8'))
        assert saved['config']['input_sha256']==row['sha256']
        assert saved['config']['protocol_sha256']==digest(root/'stabilizing_baselines.py')
        return sample,True
    start=perf_counter()
    with np.load(root/row['path'],allow_pickle=False) as z:positions=z['positions'].astype(np.float64)
    model=MODELS[algorithm](n,r,rep,period=5)
    cov=[];roles=[];series=[];total=0;joins=0;leaves=0;alg_s=0.;cpu_s=0.;graph_s=0.
    for t in range(301):
        tic=perf_counter();a=adjacency(positions[t],r);graph_s+=perf_counter()-tic
        before=model.roles.copy();pre=before|(a[:,before].any(axis=1) if before.any() else np.zeros(n,bool))
        wall=perf_counter();cpu=process_time()
        tx,j,l=model.step(t,a)
        dt_cpu=process_time()-cpu;dt=perf_counter()-wall
        alg_s+=dt;cpu_s+=dt_cpu;total+=tx;joins+=j;leaves+=l
        ds=model.roles.copy();covered=ds|(a[:,ds].any(axis=1) if ds.any() else np.zeros(n,bool))
        cov.append(covered);roles.append(ds)
        certificate=model.transport.certificate
        assert sum(x['bytes'] for x in certificate)==tx
        assert all(x['bytes']==x['senders']*x['bytes_per_sender'] for x in certificate)
        incremental={}
        for item in certificate:incremental[item['type']]=incremental.get(item['type'],0)+item['bytes']
        series.append(dict(sample_id=sample,replicate=rep,time_s=t,ds_size=int(ds.sum()),coverage_fraction=float(covered.mean()),
            full_coverage=int(covered.all()),pre_event_coverage_fraction=float(pre.mean()),bytes_sent=tx,cumulative_bytes=total,
            joins=j,leaves=l,event_compute_ms=dt*1000,event_cpu_ms=dt_cpu*1000,uncovered_nodes=list(map(int,np.flatnonzero(~covered))),
            ds_nodes=','.join(map(str,np.flatnonzero(ds))),bytes_by_type=incremental,recomputation_active=bool(model.busy),invocation=model.epoch,communication_rounds=model.last_rounds,state_moves=model.last_moves,internal_joins=model.last_internal_joins,internal_leaves=model.last_internal_leaves,rules_executed=model.last_rules,boundary_validation=model.last_boundary_validation))
    cov=np.array(cov);roles=np.array(roles);gaps=episodes(cov,sample)
    complete=[e['duration_s'] for e in gaps if not e['initialization'] and not e['right_censored']]
    observed=[e['duration_s'] for e in gaps if not e['initialization']]
    full=np.flatnonzero(cov.all(axis=1))
    summary=dict(sample_id=sample,replicate=rep,mean_ds_size=float(roles[:-1].sum(axis=1).mean()),final_ds_size=int(roles[-1].sum()),
        mean_coverage_fraction=float(cov[:-1].mean()),full_coverage_fraction=float(cov[:-1].all(axis=1).mean()),
        mean_completed_maintenance_outage_s=float(np.mean(complete)) if complete else None,
        max_observed_maintenance_outage_s=max(observed,default=0),completed_maintenance_outages=len(complete),
        censored_maintenance_outages=sum(not e['initialization'] and e['right_censored'] for e in gaps),
        total_uncovered_node_seconds=int((~cov[:-1]).sum()),total_transmitted_bytes=total,total_joins=joins,total_leaves=leaves,
        membership_changes=joins+leaves,first_full_coverage_s=int(full[0]) if len(full) else None,algorithm_compute_s=alg_s,
        algorithm_cpu_s=cpu_s,graph_construction_s=graph_s,run_wall_s=perf_counter()-start,
        total_transmitted_bytes_by_type=model.transport.bytes_by_type,
        recomputations_started=model.started,recomputations_completed=model.completed,skipped_periodic_triggers=model.skipped_triggers,
        pending_recomputation_at_end=bool(model.busy),total_communication_rounds=sum(x['communication_rounds'] for x in series),total_state_moves=sum(x['state_moves'] for x in series),internal_membership_changes=sum(x['internal_joins']+x['internal_leaves'] for x in series))
    nodes=[]
    for u in range(n):
        own=[e for e in gaps if e['node']==u and not e['initialization']]
        dur=[e['duration_s'] for e in own if not e['right_censored']]
        nodes.append(dict(sample_id=sample,node=u,ds_time_s=int(roles[:-1,u].sum()),uncovered_time_s=int((~cov[:-1,u]).sum()),
            maintenance_outages=len(own),mean_completed_outage_s=float(np.mean(dur)) if dur else None,
            max_observed_outage_s=max([e['duration_s'] for e in own],default=0),transmitted_bytes=int(model.transport.bytes_by_sender[u])))
    assert joins-leaves==summary['final_ds_size']
    assert total==sum(x['bytes_sent'] for x in series)==sum(model.transport.bytes_by_type.values())==int(model.transport.bytes_by_sender.sum())
    assert sum(e['duration_s'] for e in gaps)==summary['total_uncovered_node_seconds']
    config=dict(model.assumptions(),n=n,r_m=r,v_m_s=int(row['v_m_s']),replicate=rep,replicates=1,duration_s=300,timer_s=5,
        input_sha256=row['sha256'],protocol_sha256=digest(root/'stabilizing_baselines.py'),schedule_sha256=digest(root/'stabilizing_baselines.py'),runner_sha256=digest(root/'run_stabilizing.py'),
        seed_rule='deterministic original unique node-ID order; no randomness',
        packet_sizes_bytes={algorithm.lower()+'_hello':PACKET_BYTES,algorithm.lower()+'_state':PACKET_BYTES},
        parallel_workers=1,timing_note='CPU processing time measured separately from graph generation; invocation phases idealized to finish within 5 s, not measured network latency.',
        python=sys.version,platform=platform.platform(),mobility_guarantee='no static-graph guarantee is asserted under continuing movement')
    result=dict(config=config,summary=[summary],timeseries=series,outages=gaps,nodes=nodes,
        validation=dict(status='passed',snapshots=301,byte_lengths_checked=True,membership_balance=True,outage_durations_reconciled=True))
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,separators=(',',':'),allow_nan=False),encoding='utf-8')
    return sample,False

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--algorithm',required=True,choices=list(MODELS));ap.add_argument('--sample');ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--all',action='store_true');ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1)
    args=ap.parse_args();root=Path(__file__).resolve().parent
    with (root/'manifest.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if args.sample:rows=[row for row in rows if row['sample_id']==args.sample]
    if args.pilot:rows=[row for row in rows if int(row['n'])==150 and int(row['r_m'])==60 and int(row['v_m_s'])==10]
    if not args.sample and not args.pilot and not args.all:raise ValueError('Select --all, --pilot or --sample')
    rows.sort(key=lambda x:(int(x['n']),int(x['r_m']),int(x['v_m_s']),int(x['replicate'])),reverse=True)
    rows=rows[args.shard::args.shards]
    assert rows
    preserved={p:digest(p) for p in (root/'results_v2').glob('*.json')}
    start=perf_counter()
    for i,row in enumerate(rows,1):
        sample,skipped=simulate(root,row,args.algorithm)
        if i%10==0 or i==len(rows):print(f'{args.algorithm}: {i}/{len(rows)} samples ready; latest={sample}',flush=True)
    for path,value in preserved.items():assert digest(path)==value
    print(f'{args.algorithm} complete in {perf_counter()-start:.1f}s; {len(preserved)} MA-DS results unchanged.',flush=True)
