"""State-reading KM and Turau-MDS translated to reliable local broadcasts.

KM rules are Figure 2 (SC-MIDS), Kakugawa & Masuzawa, IPDPS 2006.
Turau rules follow the OUT/WAIT/IN plus dependent-pointer MDS description
in Tsai (2011), section 2, and Chiu (2014), section 3.1.3, Algorithm 3.
The optional lower-ID departure modification is NOT used (Chiu et al. 2014
exhibit a counterexample to that modification). See SOURCES_STABILIZING.md.
"""
import struct
import numpy as np

HEADER=struct.Struct('<BII')
STATE=struct.Struct('<Bi')  # bool/three-valued state and int32 node pointer (-1=null)
PACKET_BYTES=HEADER.size+STATE.size
KM_SOURCE='https://www.cecs.uci.edu/~papers/ipdps06/pdfs/103-APDCM-paper-1.pdf'
TURAU_SOURCE='https://doi.org/10.1016/j.ipl.2007.02.013'
TURAU_DESCRIPTION='https://ir.lib.nycu.edu.tw/bitstream/11536/47522/1/252601.pdf'
OUT,WAIT,IN=0,1,2

def km_transition(i,own,neighbors):
    """One atomic Figure-2 step. neighbors contains received (ID,(d,m))."""
    d,m=own
    independent=[j for j,(dj,mj) in neighbors if dj==1 and mj==j]
    largest=max((j for j,_ in neighbors),default=-1)
    if i>largest:                         # Rule 1
        return (1,i),1 if own!=(1,i) else 0
    if not independent:                  # Rule 2
        return (1,i),2 if own!=(1,i) else 0
    high=max(independent)
    if i>high:                           # Rule 3
        return (1,i),3 if own!=(1,i) else 0
    if m!=high:                          # Rule 4
        return (1,high),4
    if d!=0 and all(mj!=i for j,(dj,mj) in neighbors):
        return (0,m),5                   # Rule 5
    return own,0

def turau_transition(i,own,neighbors):
    """Unmodified MDS guards, not the MIS-only or lower-ID-departure variant.

    State-changing guards precede pointer-only guards when both are enabled.
    This is one permitted local guard choice under a distributed daemon.
    """
    s,p=own
    ins=[j for j,(sj,pj) in neighbors if sj==IN]
    if s==OUT and not ins:return (WAIT,p),1
    if s==WAIT and ins:return (OUT,p),2
    if s==WAIT and not ins and not any(sj==WAIT and j<i for j,(sj,pj) in neighbors):
        return (IN,-1),3
    if s==IN and ins and all(pj!=i for j,(sj,pj) in neighbors):
        return (OUT,p),4
    if s==IN and p!=-1:return (s,-1),5
    if s==OUT:
        target=ins[0] if len(ins)==1 else -1
        if p!=target:return (s,target),6 if len(ins)==1 else 7
    return own,0

class LocalStateTransport:
    def __init__(self,n):
        self.n=n;self.bytes=0;self.bytes_by_type={};self.bytes_by_sender=np.zeros(n,np.int64)
        self.cache=[{} for _ in range(n)];self.certificate=[]
    def begin(self,adj):
        self.certificate=[]
        # Link availability is the same exact boundary-discovery assumption as KW.
        self.neighbors=[tuple(map(int,np.flatnonzero(adj[i]))) for i in range(self.n)]
        self.cache=[{} for _ in range(self.n)]
    def broadcast(self,kind,epoch,values,senders):
        senders=list(map(int,senders))
        if not senders:return
        for i in senders:
            packet=HEADER.pack(0 if kind.endswith('hello') else 1,i,epoch)+STATE.pack(*values[i])
            value=tuple(map(int,STATE.unpack_from(packet,HEADER.size)))
            assert len(packet)==PACKET_BYTES
            self.bytes_by_sender[i]+=len(packet)
            for j in self.neighbors[i]:self.cache[j][i]=value
        amount=len(senders)*PACKET_BYTES
        self.bytes+=amount;self.bytes_by_type[kind]=self.bytes_by_type.get(kind,0)+amount
        self.certificate.append(dict(type=kind,senders=len(senders),bytes_per_sender=PACKET_BYTES,bytes=amount,epoch=epoch))

class Stabilizing:
    def __init__(self,n,radius,rep,period=5):
        self.n=n;self.radius=radius;self.rep=rep;self.period=period
        self.roles=np.zeros(n,bool);self.transport=LocalStateTransport(n)
        self.states=[(0,-1) for _ in range(n)]
        self.epoch=0;self.started=0;self.completed=0;self.busy=False;self.skipped_triggers=0
        self.last_rounds=0;self.last_moves=0;self.last_internal_joins=0;self.last_internal_leaves=0
        self.last_rules={};self.last_boundary_validation=None
    def selected(self,state):return state[0]==self.selected_code
    def validate_terminal(self):
        # Physical-graph independent DS/minimality checks using the discovered adjacency.
        for i in range(self.n):
            ns=self.transport.neighbors[i]
            assert self.selected(self.states[i]) or any(self.selected(self.states[j]) for j in ns)
            if self.selected(self.states[i]):
                if any(self.selected(self.states[j]) for j in ns):
                    assert any(not self.selected(self.states[j]) and sum(self.selected(self.states[k]) for k in self.transport.neighbors[j])==1 for j in ns)
            if self.name=='KM' and self.selected(self.states[i]):
                assert not any(self.selected(self.states[j]) for j in ns)
    def step(self,t,adj):
        before=self.roles.copy();initial=self.transport.bytes;self.transport.certificate=[]
        self.last_rounds=self.last_moves=self.last_internal_joins=self.last_internal_leaves=0
        self.last_rules={};self.last_boundary_validation=None
        if t%self.period==0:
            self.epoch+=1;self.started+=1
            self.transport.begin(adj)
            self.transport.broadcast(self.name.lower()+'_hello',self.epoch,self.states,range(self.n))
            for round_index in range(20*self.n+20):
                proposals=[]
                for i in range(self.n):
                    received=tuple(self.transport.cache[i].items())
                    assert set(self.transport.cache[i])==set(self.transport.neighbors[i])
                    value,rule=self.transition(i,self.states[i],received)
                    if rule:proposals.append((i,value,rule))
                if not proposals:break
                self.last_rounds+=1;self.last_moves+=len(proposals)
                for i,value,rule in proposals:
                    old=self.selected(self.states[i]);new=self.selected(value)
                    self.last_internal_joins+=int(new and not old);self.last_internal_leaves+=int(old and not new)
                    self.states[i]=value;key=str(rule);self.last_rules[key]=self.last_rules.get(key,0)+1
                self.transport.broadcast(self.name.lower()+'_state',self.epoch,self.states,[i for i,_,_ in proposals])
            else:raise RuntimeError((self.name,'did not stabilize',t,self.states))
            self.roles=np.array([self.selected(x) for x in self.states],bool)
            self.validate_terminal();self.completed+=1
            self.last_boundary_validation='dominating and minimal; no enabled local guard'
            if self.name=='KM':self.last_boundary_validation+='; independent'
        return self.transport.bytes-initial,int(np.sum(self.roles&~before)),int(np.sum(before&~self.roles))
    def assumptions(self):
        return dict(algorithm=self.name,source=self.source,version=self.version,
          periodic_s=5,communication_round_s=0,
          initialization='all ordinary; KM (d,m)=(0,null), Turau (state,pointer)=(OUT,null)',
          restart='preserve local state across boundaries; run enabled rules to quiescence at 0,5,...,300 s',
          topology='fixed physical snapshot during each idealized invocation; motion continues between boundaries; disconnected components and isolates handled separately by local rules',
          scheduling='all enabled nodes evaluate the same pre-step received state and commit in parallel; a valid synchronous distributed daemon',
          scheduling_assumption='ideal zero-duration completion within each 5 s interval, as corrected KW/MinID; no radio latency or intra-invocation outage duration measured',
          channel='reliable local broadcast, zero extra delivery delay; no MAC headers, loss, fragmentation, retransmission or clock synchronization traffic modeled',
          execution='guards read own state and only directly received cached state; graph used for radio delivery and discovery, not central selection',
          discovery='one complete state broadcast per node at every 5 s boundary; unchanged neighbors retain latest state during the invocation',
          byte_count='actual struct-packed application packet length; one broadcast counted once regardless of number of receivers; every initial beacon and state/pointer change is included',
          encoding='same 9-byte header as existing baselines, uint8 state + int32 pointer = 5 bytes; total 14 bytes per packet; null=-1',
          termination='simulator observes quiescence for accounting, not a network-wide stop command; no termination detection traffic assumed',
          metrics='post-boundary DS; t=0..299 temporal means; terminal t=300 transmissions included; net boundary membership changes match existing baselines; additional internal role transitions also recorded',
          mobility_guarantee='no uninterrupted domination or static convergence bound claimed during continuing movement',
          rule_verification=self.rule_verification)

class KM(Stabilizing):
    name='KM';selected_code=1;transition=staticmethod(km_transition);source=KM_SOURCE
    version='SC-MIDS, Kakugawa-Masuzawa 2006 Figure 2, Rules 1-5, original larger-ID priority'
    rule_verification='all five guards/actions checked directly against original full text Figure 2'

class Turau(Stabilizing):
    name='Turau';selected_code=IN;transition=staticmethod(turau_transition);source=TURAU_SOURCE
    version='unmodified Turau 2007 minimal DS, OUT/WAIT/IN plus dependent pointer'
    rule_verification='reconstructed from explicit Turau-MDS description in Tsai 2011 section 2 and Chiu 2014 section 3.1.3; original publisher full text not accessible; optional incorrect lower-ID exit modification excluded per Chiu-Chen-Tsai 2014 page 518'

MODELS={'KM':KM,'Turau':Turau}
