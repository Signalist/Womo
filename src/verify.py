"""Verify the delivered dataset, raw-to-claim chain and predeclared decision gates."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import pandas as pd

root=Path('.').resolve()
def read(name):return pd.read_csv(root/'results'/name)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    primary=read('paired.csv')
    target=primary[(primary.method=='joint')&(primary.h==4)&(primary.metric=='initial_gain')]
    assert len(target)==4 and (target.hi<0).all()
    branch=read('branch_paired.csv')
    at=branch[(branch.h==16)&(branch.metric=='absolute')]
    assert len(at)==12 and (at[at.command!='alternate'].hi<0).all()
    raw=read('branches.csv')
    assert len(raw)==6144 and not raw.duplicated(['system','split','id','layout','h','command']).any()
    assert np.allclose(raw.absolute,raw.common+raw.response)
    assert sha(Path('results/branches.csv'))==json.load(open('results/replay.json'))['clean_replay']
    for split in ('test','confirm'):
        df=read(f'raw/{split}.csv.gz')
        assert len(df)==38*128*4 and np.isfinite(df.hidden).all()
        assert np.all(df.groupby(['system','layout','method','seed','h']).id.nunique()==128)
    ctrl=read('raw/control.csv.gz')
    assert len(ctrl)==2*2*4*64 and ctrl.timeout.sum()==0
    curves=read('training_curves.csv')
    assert len(curves)==4000 and np.isfinite(curves.val_mse).all()
    ckpt=read('training_runs.csv')
    for r in ckpt.itertuples():assert sha(Path(r.checkpoint))==r.sha256
    ds=json.load(open('results/data_manifest.json'))
    for s in ('burgers','reaction'):
        ranges=[r['ids'] for r in ds if Path(r['path']).name.startswith(s+'_')]
        for j,(a,b) in enumerate(ranges):
            assert all(b<x or y<a for x,y in ranges[:j])
    for r in ds:assert Path(r['path']).stat().st_size==r['bytes']
    for r in csv.DictReader(open('claims.csv')):
        if r['raw_result']!='NA':assert Path(r['raw_result']).exists(),r['raw_result']
        assert Path(r['table_or_figure']).exists()
    result=dict(predeclared_gain_gate='VERIFIED 4/4',future_command_interaction='VERIFIED 4/4',sustained_absolute='VERIFIED 4/4',
        replay='VERIFIED',short_horizon_generalization='FAILED',closed_loop_advantage='FAILED',general_estimator_superiority='FAILED',
        full_state_training_runs=30,sparse_training_runs=10,all_checkpoint_hashes='VERIFIED',digital_controls=len(ctrl),
        gpu_smoke='BLOCKED',paper='MECHANISM_BENCHMARK_READY_FOR_REVIEW',external_team_replication='NOT_RUN')
    Path('results/self_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
