import numpy as np
from dmds_degree_backoff import DegreeBackoffModel
for m in (1,2):
    for n in (1,2,8):
        graph=np.ones((n,n),bool);np.fill_diagonal(graph,False)
        model=DegreeBackoffModel(n,20,seed=17,spec={'k':m})
        assert model.initialize(None,None,graph)==6*n
        for _ in range(3):
            tx,joins,leaves=model.step(None,None,graph)
            # Equal degrees and jitter shorter than delivery latency cause
            # every clique node to decide before any Select can arrive.
            assert all(x.role for x in model.nodes)
            assert tx==11*n
            assert model.last_duration_s<.122
print('Finite-delay clique, isolated-node, encoding and no-premature-receipt tests passed.')