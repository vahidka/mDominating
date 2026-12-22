"""Algorithm 1: previous-interval DmDS, fixed-width 6-byte Hello.
All decisions at a boundary precede delivery of boundary packets.
Radio adjacency is used only for delivery, never for local decision inputs.
Startup Hello is sent at t=0; subsequent Hello and decisions at 5..300 s.
"""
from dataclasses import dataclass, field
import struct
import numpy as np

@dataclass
class Node:
    id: int
    role: bool = False
    records: dict = field(default_factory=dict)
    heard: set = field(default_factory=set)
    neighborhood: set = field(default_factory=set)
    coverage: set = field(default_factory=set)

class PreviousIntervalModel:
    def __init__(self,n,radius,seed=0,timer=5,spec=None):
        self.nodes=[Node(i,neighborhood={i}) for i in range(n)]
        self.m=int((spec or {}).get('k',1))
        assert self.m>=1
        self.timer=timer
    def deliver(self,packets,adjacency):
        total=0
        for kind,sender,role in packets:
            wire=struct.pack('<BI',kind,sender)
            if kind==0: wire+=struct.pack('<?',role)
            assert len(wire)==(6 if kind==0 else 5)
            total+=len(wire)
            msg_type,v=struct.unpack('<BI',wire[:5])
            announced=struct.unpack('<?',wire[5:])[0] if msg_type==0 else msg_type==1
            for receiver in np.flatnonzero(adjacency[v]):
                node=self.nodes[int(receiver)]
                node.records[v]=announced
                node.heard.add(v)
        return total
    def initialize(self,positions,velocities,adjacency):
        return self.deliver([(0,node.id,node.role) for node in self.nodes],adjacency)
    def step(self,positions,velocities,adjacency):
        before=np.array([x.role for x in self.nodes],bool)
        packets=[]
        for node in self.nodes:
            node.records={v:role for v,role in node.records.items() if v in node.heard}
            node.neighborhood={node.id}|node.heard
            node.coverage={v for v in node.heard if node.records[v]}
            node.heard=set()
            node.role=False
            if len(node.coverage)<self.m:
                node.role=True
                node.coverage.add(node.id)
                packets.append((1,node.id,True))
            elif before[node.id]:
                packets.append((2,node.id,False))
        # Nothing has yet been received from any current-boundary decision.
        after=np.array([x.role for x in self.nodes],bool)
        total=self.deliver(packets,adjacency)
        total+=self.deliver([(0,node.id,node.role) for node in self.nodes],adjacency)
        assert total==6*len(self.nodes)+5*int(np.count_nonzero(after | (before & ~after)))
        return total,int(np.count_nonzero(after & ~before)),int(np.count_nonzero(before & ~after))