"""Local-message MA-DS implementation of main.tex Algorithms 1 and 2."""
from dataclasses import dataclass, field
import math
import struct
import numpy as np

PRIORITY = struct.Struct('<Id')  # gain and lifetime; negative ID is derived from the tuple ID

def encode_priority(p):
    return PRIORITY.pack(*p[:2])

def encode_message(kind, sender, payload=None):
    types = {'Hello': 0, 'Select': 1, 'Cover-request': 2, 'Leave': 3}
    out = bytearray(struct.pack('<BI', types[kind], sender))
    if kind == 'Hello':
        p, v, coverage, summary, request = payload
        out += struct.pack('<6dI', *p, *v, len(coverage))
        for u in sorted(coverage): out += struct.pack('<I', u)
        out += struct.pack('<I', len(summary))
        for u, r, pri in summary:
            out += struct.pack('<I?', u, r) + encode_priority(pri)
        out += struct.pack('<?', request)
    return bytes(out)

def link_lifetime(relative_position, relative_velocity, safe_range):
    a = float(relative_velocity @ relative_velocity)
    b = float(relative_position @ relative_velocity)
    c = float(relative_position @ relative_position - safe_range**2)
    if c >= 0: return 0.0
    if a == 0: return math.inf
    return (-b + math.sqrt(max(0.0, b*b - a*c))) / a

@dataclass
class Node:
    id: int
    horizon: float
    role: bool = False
    request: bool = False
    records: dict = field(default_factory=dict)
    heard: set = field(default_factory=set)
    coverage: set = field(default_factory=set)
    summary: tuple = ()
    priority: tuple = ()

    def __post_init__(self):
        self.priority = (1, self.horizon, -self.id)
        self.summary = ((self.id, False, self.priority),)

    def receive(self, kind, sender, payload):
        if kind == 'Hello':
            p, v, cov, summary, request = payload
            _, role, pri = next(item for item in summary if item[0] == sender)
            self.records[sender] = dict(p=p.copy(), v=v.copy(), role=role,
                C=set(cov), P=pri, S=summary, request=request)
            self.heard.add(sender)
        elif sender in self.records:
            record = self.records[sender]
            if kind == 'Select': record.update(role=True, request=False)
            elif kind == 'Leave': record.update(role=False, C=set(), request=False)
            elif kind == 'Cover-request': record['request'] = True

    def calculate(self, position, velocity, safe_range, timer):
        self.coverage = {u for u, b in self.records.items() if b['role']}
        if self.role: self.coverage.add(self.id)
        lifetime = {u: link_lifetime(b['p'] - position, b['v'] - velocity, safe_range)
                    for u, b in self.records.items()}
        need = not self.role and (not self.coverage or
            max(lifetime[u] for u in self.coverage) <= timer)
        q = {u for u, b in self.records.items() if not b['C'] or b['request']}
        if need: q.add(self.id)
        ell = min([self.horizon] + [lifetime[u] for u in q if u != self.id])
        self.priority = (len(q), ell, -self.id)
        return need, q

    def hello(self, position, velocity):
        return (position.copy(), velocity.copy(), frozenset(self.coverage),
                self.summary, self.request)

    def tick(self, position, velocity, safe_range, timer, rng):
        self.records = {u:b for u,b in self.records.items() if u in self.heard}
        need, q = self.calculate(position, velocity, safe_range, timer)
        outgoing = []
        join = False
        if not self.role:
            if need and self.request:
                join = True
            else:
                eligible = [p for b in self.records.values() for u,r,p in b['S']
                            if u != self.id and not r and p[0] > 0]
                if self.priority[0] > 0 and all(self.priority > p for p in eligible):
                    join = True
                else:
                    self.request = need
                    if self.request: outgoing.append(('Cover-request', None))
            if join:
                self.role = True
                self.coverage.add(self.id)
                self.request = False
                outgoing.append(('Select', None))
        elif not q and self.coverage - {self.id} and all(
                b['C'] - {self.id} for b in self.records.values()):
            if rng.random() < 0.5:
                outgoing.append(('Leave', None))
                self.role = False
                self.request = False
        self.calculate(position, velocity, safe_range, timer)
        self.summary = ((self.id, self.role, self.priority),) + tuple(
            (u,b['role'],b['P']) for u,b in sorted(self.records.items()))
        outgoing.append(('Hello', self.hello(position, velocity)))
        self.heard.clear()
        return outgoing

class MADS:
    def __init__(self, n, radius, seed, timer=1.0, horizon=10.0, margin_fraction=0.05):
        self.nodes = [Node(i, horizon) for i in range(n)]
        self.rng = np.random.default_rng(seed)
        self.safe_range = radius * (1 - margin_fraction)
        self.timer = timer

    def deliver(self, outgoing, adjacency):
        total = 0
        for sender, messages in outgoing:
            for kind, payload in messages:
                total += len(encode_message(kind, sender, payload))
                for receiver in np.flatnonzero(adjacency[sender]):
                    self.nodes[int(receiver)].receive(kind, sender, payload)
        return total

    def initialize(self, positions, velocities, adjacency):
        return self.deliver([(i,[('Hello',n.hello(positions[i],velocities[i]))])
                            for i,n in enumerate(self.nodes)], adjacency)

    def step(self, positions, velocities, adjacency):
        # All nodes decide before any current-round messages are delivered.
        # Expired physical links cannot provide current direct coverage.
        for i,node in enumerate(self.nodes):
            valid = set(map(int, np.flatnonzero(adjacency[i])))
            node.records = {u:b for u,b in node.records.items() if u in valid}
            node.heard.intersection_update(valid)
        before = np.array([n.role for n in self.nodes], dtype=bool)
        outgoing = [(i,n.tick(positions[i],velocities[i],self.safe_range,self.timer,self.rng))
                    for i,n in enumerate(self.nodes)]
        total = self.deliver(outgoing, adjacency)
        after = np.array([n.role for n in self.nodes], dtype=bool)
        return total, int(np.sum(after & ~before)), int(np.sum(before & ~after))
