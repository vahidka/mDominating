"""Pilot ideal synchronous rounds compressed into each 5-second boundary.

No specific radio latency is asserted. All phases use the boundary topology,
finish at that boundary, and every original broadcast is counted. This is an
optimistic zero-duration limit of completion within the five-second period.
"""
import numpy as np
from baselines import KuhnWattenhofer,MinID

class FastPeriodic:
    def step(self,t,adj):
        before=self.roles.copy();initial=self.transport.bytes
        self.transport.begin();self.transport.expire(adj)
        if t%self.period==0:
            assert not self.busy
            self.beacon(adj)
            self.start(t)
            rounds=0
            while self.busy:
                # t+1 is a non-trigger stamp. Original advance() executes
                # exactly one synchronous message round on each call.
                super().advance(t+1,adj)
                rounds+=1
                if rounds>2*self.n+30:raise RuntimeError('Synchronous run did not finish')
            self.last_communication_rounds=rounds
            assert self.completed==self.started and self.skipped_triggers==0
        return self.transport.bytes-initial,int(np.sum(self.roles&~before)),int(np.sum(before&~self.roles))
    def assumptions(self):
        result=super().assumptions()
        result.update(communication_round_s=0,periodic_s=5,
            execution='original local message phases; all broadcasts counted; synchronous phases compressed to each 5 s boundary',
            restart='recompute fully at 0,5,...,300 s; no skipped triggers',
            initial_selection='first DS computed at t=0 before the post-event observation',
            topology='each invocation uses the topology at its boundary; movement continues between boundaries',
            scheduling_assumption='ideal instantaneous completion within the 5 s interval; no measured radio latency; intermediate intra-invocation coverage gaps not sampled',
            completion='KW uses its fixed phase count; MinID simulator observes local termination; no distributed termination-detection traffic is modeled')
        return result

class FastKW(FastPeriodic,KuhnWattenhofer):pass
class FastMinID(FastPeriodic,MinID):pass
MODELS={'KW':FastKW,'MinID':FastMinID}
