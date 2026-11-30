"""Recompute primary endpoints without changing the archive or method choice."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import rows_for,boot_stats
from study import Condition

def main():
    metrics=rows_for('test')
    assert {int(s) for s in metrics}==set(range(10000,10128))
    keys=list(metrics)
    archive=json.loads(Path('results/test_summary.json').read_text())
    for n in archive:
        actual=boot_stats(metrics,keys,n)
        for k in actual:
            for item in ['mean','effect','ci']:
                assert np.allclose(actual[k][item],archive[n][k][item],rtol=1e-11,atol=1e-11)
    s=pd.read_csv('results/streaming.csv')
    scores=json.loads(Path('results/test_scores.json').read_text())
    assert len(s)==len(s.drop_duplicates(['method','seed']))==512
    for r in s.itertuples():
        index=0 if r.method=='r0' else scores[str(r.seed)][r.method]['index']
        assert r.rank==index
    fine=pd.read_csv('results/refine_summary_rows.csv')
    assert len(fine.drop_duplicates(['seed','branch','state']))==1536
    assert fine[['J32','J64','fine_best_known']].gt(0).all().all()
    assert len(pd.read_csv('results/fine_reference.csv'))==128
    fe=json.loads(Path('results/physics.json').read_text())
    assert len(fe['rows'])==32 and max(r['ref_rel'] for r in fe['rows'])<1e-10
    print('PASS: 128 independent cases, all archived paired endpoints, 512 online choices, 1536 mesh audits, 128 fine references, 32 physics checks.')
if __name__=='__main__':
    main()
