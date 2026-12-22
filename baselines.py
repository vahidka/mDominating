"""Message-based Yen-Chen, Kuhn-Wattenhofer and MinID baseline models.

Paper equations are separated from simulation scheduling. See each model's
assumptions() for the mobility/communication adaptations used in the experiment.
"""
import struct
import numpy as np

YC_SOURCE='https://people.cs.nycu.edu.tw/~lhyen/files/papers/ss_manet_WiNA.pdf'
KW_SOURCE='https://disco.ethz.ch/alumni/pascalv/refs/ds_2003_kuhn.pdf'
HEADER=struct.Struct('<BII')  # packet type, sender ID, invocation ID
FORMATS={
 'hello':(0,struct.Struct('<?B')),
 'yc_state':(1,struct.Struct('<?B')),
 'degree':(2,struct.Struct('<I')),
 'degree1':(3,struct.Struct('<I')),
 'active':(4,struct.Struct('<?')),
 'a':(5,struct.Struct('<I')),
 'weight':(6,struct.Struct('<d')),
 'color':(7,struct.Struct('<?')),
 'dynamic':(8,struct.Struct('<I')),
 'gamma1':(9,struct.Struct('<I')),
 'choice':(10,struct.Struct('<?')),
 'commit':(11,struct.Struct('<?')),
 'min_status':(12,struct.Struct('<??')),
}

class Transport:
    def __init__(self,n):
        self.n=n;self.neighbors=[set() for _ in range(n)]
        self.cache=[{} for _ in range(n)]
        self.bytes=0;self.bytes_by_type={};self.bytes_by_sender=np.zeros(n,dtype=np.int64)
        self.certificate=[]
    def expire(self,adj):
        # Same instantaneous physical-link invalidation assumption as MA-DS.
        for i in range(self.n):
            valid=set(map(int,np.flatnonzero(adj[i])))
            lost=self.neighbors[i]-valid
            self.neighbors[i].intersection_update(valid)
            if lost:
                for records in self.cache[i].values():
                    for j in lost:records.pop(j,None)
    def broadcast(self,kind,epoch,values,adj,senders=None):
        code,fmt=FORMATS[kind]
        senders=range(self.n) if senders is None else senders
        total=0
        for sender in senders:
            vals=tuple(values[sender])
            packet=HEADER.pack(code,int(sender),int(epoch))+fmt.pack(*vals)
            decoded=fmt.unpack_from(packet,HEADER.size)
            size=len(packet);total+=size;self.bytes_by_sender[sender]+=size
            for receiver in np.flatnonzero(adj[sender]):
                receiver=int(receiver);self.neighbors[receiver].add(int(sender))
                self.cache[receiver].setdefault(kind,{})[int(sender)]=(int(epoch),decoded)
        self.bytes+=total
        self.bytes_by_type[kind]=self.bytes_by_type.get(kind,0)+total
        if total:self.certificate.append(dict(type=kind,senders=len(senders),bytes_per_sender=HEADER.size+fmt.size,bytes=total,epoch=int(epoch)))
        return total
    def get(self,i,kind,j,epoch=None,default=(0,)):
        item=self.cache[i].get(kind,{}).get(j)
        return default if item is None or (epoch is not None and item[0]!=epoch) else item[1]
    def closed_values(self,i,kind,own,epoch,default=(0,)):
        return [own]+[self.get(i,kind,j,epoch,default)[0] for j in self.neighbors[i]]
    def begin(self):
        self.certificate=[]

class Baseline:
    def __init__(self,n,radius,rep,period=5):
        self.n=n;self.radius=radius;self.rep=rep;self.period=period
        self.roles=np.zeros(n,bool);self.transport=Transport(n)
        self.rng=np.random.default_rng(np.random.SeedSequence([20261023,n,int(radius),rep]))
        self.epoch=0;self.busy=False;self.completed=0;self.started=0;self.skipped_triggers=0
    def beacon(self,adj):
        self.transport.broadcast('hello',0,[(bool(x),0) for x in self.roles],adj)
    def step(self,t,adj):
        before=self.roles.copy();initial_bytes=self.transport.bytes
        self.transport.begin();self.transport.expire(adj)
        if t%self.period==0:self.beacon(adj)
        self.advance(t,adj)
        return (self.transport.bytes-initial_bytes,int(np.sum(self.roles & ~before)),int(np.sum(before & ~self.roles)))
    def common_assumptions(self):
        return dict(periodic_s=5,communication_round_s=1,
            discovery='beacon every 5 s; any received packet discovers its direct sender',
            invalidation='cached direct links are removed when physically unavailable, as in MA-DS',
            channel='reliable local broadcast; zero extra delivery delay at round boundary; no loss, MAC, fragmentation or retransmissions',
            byte_count='actual packed payload length, broadcast counted once independent of reception count',
            encoding='little endian; header type uint8 + sender uint32 + invocation uint32 = 9 bytes; bool=1, uint32=4, float64=8 bytes',
            execution='node computations use own state and cached messages only; current graph is used by radio delivery, link-loss sensor and measurement, not to choose DS centrally',
            topology='moves every recorded second; no frozen-topology oracle is used during multi-round calculations',
            metrics='post-event observations at integer seconds; time averages use t=0..299; t=300 is terminal; startup byte and terminal transmissions included')

class YenChen(Baseline):
    name='YenChen'
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.g=np.zeros(self.n,dtype=np.uint8)  # UNDER=0,EQUAL=1,OVER=2
        self.deadline=np.full(self.n,-1,dtype=int)
    def state(self,i,j):
        return self.transport.get(i,'yc_state',j,default=(False,0))
    def beacon(self,adj):
        self.transport.broadcast('yc_state',self.current_t,[(bool(self.roles[i]),int(self.g[i])) for i in range(self.n)],adj)
    def step(self,t,adj):
        self.current_t=t
        return super().step(t,adj)
    def conditions(self,i):
        states=[self.state(i,j) for j in self.transport.neighbors[i]]
        delta=sum(bool(x) for x,g in states);degree=len(states)
        correct=2 if self.roles[i] or delta>1 else (1 if delta==1 else 0)
        c4=degree<1 and not self.roles[i]
        c5=degree>=1 and not self.roles[i] and any(g==0 for x,g in states)
        c6=degree>=1 and self.roles[i] and all(g==2 for x,g in states)
        return correct,c4,c5,c6
    def schedule(self,t):
        for i in range(self.n):
            correct,c4,c5,c6=self.conditions(i)
            if correct!=self.g[i] or c4 or c5 or c6:
                if self.deadline[i]<0:self.deadline[i]=t+int(self.rng.integers(1,6))
            else:self.deadline[i]=-1
    def advance(self,t,adj):
        self.schedule(t)
        due=list(map(int,np.flatnonzero((self.deadline>=0)&(self.deadline<=t))))
        decisions=[]
        for i in due:
            correct,c4,c5,c6=self.conditions(i)
            role=True if c4 or c5 else (False if c6 else bool(self.roles[i]))
            delta=sum(bool(self.state(i,j)[0]) for j in self.transport.neighbors[i])
            g=2 if role or delta>1 else (1 if delta==1 else 0)
            decisions.append((i,role,g))
        for i,role,g in decisions:self.roles[i]=role;self.g[i]=g;self.deadline[i]=-1
        if due:self.transport.broadcast('yc_state',t,[(bool(self.roles[i]),int(self.g[i])) for i in range(self.n)],adj,senders=due)
        self.schedule(t)
    def assumptions(self):
        return dict(self.common_assumptions(),algorithm=self.name,source=YC_SOURCE,
            version='Algorithm 1, event-driven MANET transformation, conditions C1-C6, k=1',
            periodic_meaning='5 s neighbor/state beacons; roles are not periodically reset',
            backoff='uniform integer {1,2,3,4,5} seconds, scheduled only while a guard is enabled; reset/cancel on guards becoming false',
            adaptation='random backoff quantized to the dataset second; simultaneous equal-time expirations evaluate cached states before the batch is broadcast',
            caveat='paper discusses possible instability from concurrency, stale and indirect state; no minimality or convergence guarantee claimed under continuing mobility',
            isolation='C4 selects nodes with fewer than k=1 neighbors; components handled without adding edges')

class KuhnWattenhofer(Baseline):
    name='KW'
    def start(self,t):
        self.epoch+=1;self.started+=1;self.busy=True;self.start_t=t;self.phase=0
        self.x=np.zeros(self.n);self.gray=np.zeros(self.n,bool);self.dynamic=np.array([len(x)+1 for x in self.transport.neighbors])
        self.gamma=np.ones(self.n);self.degree2=np.zeros(self.n,dtype=int);self.degree1=np.zeros(self.n,dtype=int)
        self.active=np.zeros(self.n,bool);self.a=np.zeros(self.n,dtype=int);self.choice=np.zeros(self.n,bool)
    def send(self,kind,values,adj):
        self.transport.broadcast(kind,self.epoch,[(x.item() if isinstance(x,np.generic) else x,) for x in values],adj)
    def maximum(self,kind,own,i,default=(0,)):
        return max(self.transport.closed_values(i,kind,own,self.epoch,default))
    def advance(self,t,adj):
        if t%self.period==0:
            if not self.busy:self.start(t);return
            self.skipped_triggers+=1
        if not self.busy:return
        p=self.phase
        if p==0:
            self.degree=np.array([len(x) for x in self.transport.neighbors]);self.send('degree',self.degree,adj)
        elif p==1:
            self.degree1=np.array([self.maximum('degree',self.degree[i],i) for i in range(self.n)])
            self.send('degree1',self.degree1,adj)
        elif p in (10,20):
            self.dynamic=np.array([int(not self.gray[i])+sum(not self.transport.get(i,'color',j,self.epoch,(False,))[0] for j in self.transport.neighbors[i]) for i in range(self.n)])
            self.send('dynamic',self.dynamic,adj)
        elif p in (11,21):
            self.gamma1=np.array([self.maximum('dynamic',self.dynamic[i],i) for i in range(self.n)])
            self.send('gamma1',self.gamma1,adj)
        elif p==22:
            probabilities=np.minimum(1,self.x*np.log(self.degree2+1))
            self.choice=self.rng.random(self.n)<probabilities
            self.send('choice',self.choice,adj)
        elif p==23:
            new=self.choice.copy()
            for i in range(self.n):
                if not self.choice[i] and not any(self.transport.get(i,'choice',j,self.epoch,(False,))[0] for j in self.transport.neighbors[i]):new[i]=True
            self.roles=new;self.choice=new;self.send('commit',new,adj)
            self.busy=False;self.completed+=1
        else:
            if p<10:l=1;offset=p-2
            else:l=0;offset=p-12
            m=1-offset//4;inner=offset%4
            if p==2:
                self.degree2=np.array([self.maximum('degree1',self.degree1[i],i) for i in range(self.n)])
                self.gamma=self.degree2.astype(float)+1
            if p==12:
                self.gamma=np.array([self.maximum('gamma1',self.gamma1[i],i) for i in range(self.n)],dtype=float)
            if inner==0:
                self.active=self.dynamic>=np.maximum(1,self.gamma)**(l/(l+1))
                self.send('active',self.active,adj)
            elif inner==1:
                self.a=np.array([0 if self.gray[i] else int(self.active[i])+sum(bool(self.transport.get(i,'active',j,self.epoch,(False,))[0]) for j in self.transport.neighbors[i]) for i in range(self.n)])
                self.send('a',self.a,adj)
            elif inner==2:
                for i in range(self.n):
                    if self.active[i]:
                        a1=self.maximum('a',self.a[i],i)
                        self.x[i]=max(self.x[i],max(1,a1)**(-m/(m+1)))
                self.send('weight',self.x,adj)
            else:
                for i in range(self.n):
                    if self.x[i]+sum(float(self.transport.get(i,'weight',j,self.epoch,(0.,))[0]) for j in self.transport.neighbors[i])>=1-1e-12:self.gray[i]=True
                self.send('color',self.gray,adj)
                # Message-based dynamic degree for the next phase, after delivery.
                self.dynamic=np.array([int(not self.gray[i])+sum(not self.transport.get(i,'color',j,self.epoch,(False,))[0] for j in self.transport.neighbors[i]) for i in range(self.n)])
        self.phase+=1
    def assumptions(self):
        return dict(self.common_assumptions(),algorithm=self.name,source=KW_SOURCE,
            version='Algorithm 3 (global maximum degree unknown) followed by Algorithm 1 randomized rounding and uncovered-node fallback',
            kw_parameter_k=2,communication_phases=24,
            restart='attempt at 0,5,...,300 s; skip if previous invocation is active; old DS remains until final local commit',
            initial_selection='all ordinary until first 24-round calculation completes at t=24',
            completion='fixed phase count known by all nodes; no central DS selection or global degree computation',
            caveat='the approximation theorem assumes a fixed graph; changing links during these round-by-round executions invalidate that static guarantee; actual coverage is measured independently')

class MinID(Baseline):
    name='MinID'
    def start(self,t):
        self.epoch+=1;self.started+=1;self.busy=True;self.phase=0;self.start_t=t
        self.active=np.ones(self.n,bool);self.selected=np.zeros(self.n,bool)
    def advance(self,t,adj):
        if t%self.period==0:
            if not self.busy:self.start(t);return
            self.skipped_triggers+=1
        if not self.busy:return
        if self.phase%2==0:
            for i in range(self.n):
                if self.active[i] and any(self.transport.get(i,'min_status',j,self.epoch,(True,False))[1] for j in self.transport.neighbors[i]):self.active[i]=False
                if not self.active[i]:self.roles[i]=self.selected[i]
            self.transport.broadcast('min_status',self.epoch,[(bool(self.active[i]),bool(self.selected[i])) for i in range(self.n)],adj)
            if not self.active.any():self.busy=False;self.completed+=1
        else:
            winners=[]
            for i in range(self.n):
                if self.active[i] and all(i<j for j in self.transport.neighbors[i] if self.transport.get(i,'min_status',j,self.epoch,(True,False))[0]):winners.append(i)
            for i in winners:self.active[i]=False;self.selected[i]=True;self.roles[i]=True
            self.transport.broadcast('min_status',self.epoch,[(bool(self.active[i]),bool(self.selected[i])) for i in range(self.n)],adj)
        self.phase+=1
    def assumptions(self):
        return dict(self.common_assumptions(),algorithm=self.name,source='locally defined deterministic baseline',
            version='iterative lowest-ID selection among uncovered neighbors; two communication phases per iteration',
            restart='attempt at 0,5,...,300 s; skip if previous invocation still has unresolved nodes',
            handover='local incremental handover; old membership retained while local candidate state unresolved; new winners activate and announce, covered candidates retire old membership after a new selected neighbor is announced',
            completion='simulator observes all local candidate states resolved for scheduling nonoverlapping invocations only; no global state is supplied to selection rules; no network termination-detection protocol modeled',
            caveat='static graph yields a dominating independent set; mobility during construction can invalidate cached coverage; measured physical coverage may fall below 100 percent')

MODELS={'YenChen':YenChen,'KW':KuhnWattenhofer,'MinID':MinID}
