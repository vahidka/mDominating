"""Pilot degree-backoff DmDS. Epoch topology frozen during finite-delay selection.
W=120*tau, jitter U[0,tau), tau=1 ms. All packet receipts are heap events.
Local degree is from messages in the preceding interval, not global adjacency.
Existing role records are not counted in the new epoch. Only fresh Select counts.
"""
import heapq
import struct
import numpy as np
from dmds_previous_interval import Node

class DegreeBackoffModel:
    def __init__(self,n,radius,seed=0,timer=5,spec=None):
        self.nodes=[Node(i,neighborhood={i}) for i in range(n)]
        self.m=int((spec or {}).get('k',1))
        self.timer=timer
        self.tau=0.001
        self.window=120*self.tau
        self.rng=np.random.default_rng(seed)
        self.last_duration_s=0.
        self.last_max_wait_s=0.
    def initialize(self,positions,velocities,adjacency):
        for sender in range(len(self.nodes)):
            wire=struct.pack('<BI?',0,sender,False)
            _,v,role=struct.unpack('<BI?',wire)
            for u in np.flatnonzero(adjacency[v]):
                self.nodes[int(u)].records[v]=role
                self.nodes[int(u)].heard.add(v)
        return 6*len(self.nodes)
    def step(self,positions,velocities,adjacency):
        before=np.array([x.role for x in self.nodes],bool)
        events=[];seq=0;total=0;latest=0.
        recipients=[np.flatnonzero(row) for row in adjacency]
        def send(kind,v,role,when):
            nonlocal seq,total
            wire=struct.pack('<BI',kind,v)+(struct.pack('<?',role) if kind==0 else b'')
            assert len(wire)==(6 if kind==0 else 5)
            total+=len(wire)
            seq+=1
            heapq.heappush(events,(when+self.tau,0,seq,wire))
        waits=[]
        for node in self.nodes:
            node.records={v:role for v,role in node.records.items() if v in node.heard}
            node.neighborhood={node.id}|node.heard
            degree=len(node.heard)
            node.heard=set()
            node.coverage=set()
            node.role=False
            wait=self.window/(degree+1)+float(self.rng.uniform(0,self.tau))
            waits.append(wait);seq+=1
            heapq.heappush(events,(wait,1,seq,node.id))
            send(0,node.id,False,0.)
        while events:
            when,kind,_,payload=heapq.heappop(events)
            latest=max(latest,when)
            if kind==0:
                msg,v=struct.unpack('<BI',payload[:5])
                role=struct.unpack('<?',payload[5:])[0] if msg==0 else msg==1
                for receiver in recipients[v]:
                    node=self.nodes[int(receiver)]
                    node.records[v]=role
                    node.heard.add(v)
                    if msg==1:node.coverage.add(v)
                    elif msg==2:node.coverage.discard(v)
            else:
                node=self.nodes[payload]
                if len(node.coverage)<self.m:
                    node.role=True
                    node.coverage.add(node.id)
                    send(1,node.id,True,when)
                elif before[node.id]:
                    send(2,node.id,False,when)
        after=np.array([x.role for x in self.nodes],bool)
        assert total==6*len(self.nodes)+5*int(np.count_nonzero(after | (before & ~after)))
        self.last_duration_s=latest
        self.last_max_wait_s=max(waits)
        assert latest<self.timer
        assert np.all(after | ((adjacency @ after.astype(np.int32))>=self.m))
        return total,int(np.count_nonzero(after & ~before)),int(np.count_nonzero(before & ~after))