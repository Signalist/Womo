"""Check direction, effect size, grouping, archive integrity, and the two-voltage causal interface."""
import hashlib
import json
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from battery_eval import features
from battery_history import history
from load_transfer import design
from extension_stats import paired
from frozen_replay import numeric_digest

OUT=Path("results/extension")

def audit_control(exact_reference):
    table=pd.read_csv(OUT/"feedback_summary.csv")
    report=[]
    for split,start in [("test",102000),("confirm",104000)]:
        df=pd.read_csv(OUT/f"feedback_{split}.csv")
        for system,g in df.groupby("system"):
            assert set(g.id)==set(range(start,start+768)) and len(g)==768*8
            if exact_reference:
                assert g.timeouts.sum()==0
            assert (g[g.timeouts==0].groupby(["id","layout"])["first"].nunique()==1).all()
            raw=g.pivot(index="id",columns=["layout","interval"],values="J")
            diff=raw["crossed"]-raw["locked"]
            summary=table[(table.system==system)&(table.split==split)].set_index(["metric","interval"])
            for k in (1,4,8,16):
                values=paired(diff[k],denom=raw["locked",k])
                assert np.allclose(summary.loc[("cost_pct",k),["estimate","lo","hi"]].to_numpy(dtype=float),list(values.values()))
            assert summary.loc[("cost_pct",1),"lo"]>-1 and summary.loc[("cost_pct",1),"hi"]<1
            assert summary.loc[("cost_pct",16),"estimate"]<-1 and summary.loc[("cost_pct",16),"hi"]<0
            assert summary.loc[("interaction_vs1",16),"hi"]<0
            assert (summary.loc[("cost_pct",8),"hi"]<0)==(system=="burgers")
            report.append(dict(split=split,system=system,episodes=768,ties_commit=float((diff[16]==0).mean()),
                               median_commit_delta=float(diff[16].median()),trim5_each_tail_delta=float(np.sort(diff[16])[38:-38].mean())))
    integrator=pd.read_csv(OUT/"integrator.csv")
    for example in integrator.itertuples(index=False):
        expected=np.prod(1-(1+example.delta)/np.arange(1,example.revisions+1))
        assert abs(expected-example.terminal_error)<1e-13
    mech=table[(table.split=="mechanism")&(table.updates=="hold_gain")&(table.metric=="interaction_vs1")]
    assert len(mech)==2 and (mech.hi<0).all()
    replay=json.loads((OUT/"action_replay.json").read_text())
    assert sum(r["rollouts"] for r in replay)==24576 and max(r["worst_abs_diff"] for r in replay)<1e-10
    return report

def grid_sensitivity():
    from action_grid import summarize
    raw=pd.read_csv(OUT/"action_grid.csv")
    assert len(raw)==6144
    assert not raw.duplicated(["id","system","layout","interval","candidates"]).any()
    assert set(raw.id)==set(range(134000,134384))
    table=summarize(raw)
    published=pd.read_csv(OUT/"action_grid_summary.csv")
    pd.testing.assert_frame_equal(table,published,atol=1e-12,rtol=1e-12)
    commit=table[(table.candidates==65)&(table.metric=="relative_mean_pct")&(table.interval==16)]
    assert len(commit)==2
    gate=(commit.hi<0)&(commit.estimate< -1)
    replay=json.loads((OUT/"action_grid_replay.json").read_text())
    assert sum(r["rollouts"] for r in replay)==6144 and max(r["worst_abs_diff"] for r in replay)<1e-10
    return dict(commitment_both="VERIFIED" if gate.all() else "FAILED",plants=commit[["system","estimate","lo","hi"]].to_dict("records"))

def audit_measurements():
    report=[]
    clock_df=pd.read_csv(OUT/"battery_clock_cells.csv")
    phases=pd.read_csv(OUT/"battery_phase_current.csv")
    assert len(phases)==28 and phases.rest_max_A.max()==0 and phases.loaded_min_A.min()>.25
    groups=pd.read_csv(OUT/"battery_summary.csv")
    for split,n in [("room",128987),("hot",111491)]:
        df=pd.read_csv(OUT/f"battery_{split}_predictions.csv.gz")
        assert len(df)==n and not df.duplicated(["cell","step"]).any()
        assert (df.time_y-df.time_origin).between(.85,1.15).all()
        scores=df.assign(cross=(1000*(df.tree_cross-df.y1))**2,
                         locked=(1000*(df.tree_locked-df.y1))**2).groupby(["group","cell"])[["cross","locked"]].mean()
        diff=scores.cross-scores.locked
        s=groups[(groups.split==split)&(groups.method=="tree_cross")&(groups.reference=="tree_locked")&(groups.metric=="mse_mV2")].set_index("subset")
        assert len(diff)==8 and (diff<0).all() and s.loc["all","hi"]<0 and s.loc["high_minus_low","hi"]<0
        assert np.isclose(s.loc["all","rmse"],scores.cross.mean()**.5) and np.isclose(s.loc["all","estimate"],diff.mean())
        clock=clock_df[clock_df.split==split].pivot(index="cell",columns="method",values="mse_mV2")
        assert len(clock)==8 and (clock.tree_cross<clock.tree_locked).all()
        report.append(dict(split=split,events=n,cells=len(scores),fixed_timer_cross_rmse=float(clock.tree_cross.mean()**.5),
                           fixed_timer_locked_rmse=float(clock.tree_locked.mean()**.5)))
    data=pd.read_csv(OUT/"load_cells.csv").query("split=='signed'")
    signed={}
    for sub in ("charge","reversal"):
        d=data[data.subset==sub]
        t=d.pivot(index="cell",columns="model",values="mse_mV2")
        assert len(t)==4 and (t.cross<t.fixed).all() and (t.cross<t.locked).all()
        signed[sub]=int(d[d.model=="cross"].n.sum())
    source=json.loads((OUT/"battery_source_replay.json").read_text())
    assert sum(source["exact_source_rows"].values())==418637
    return report,signed

def causal():
    # An adversarially changed scored/hidden channel cannot change any allowed input.
    rng=np.random.default_rng(77)
    d=pd.DataFrame(rng.uniform(.5,4,(48,11)),columns=[
        "old_i","new_i","anchor_v","last_loaded_v","first_rest_v","temperature",
        "rest_start_gap","rest_span","to_origin","ah_past","y1"])
    d["cell"]="a"
    d["time_origin"]=np.arange(len(d))
    for mode,hidden in [("cross","first_rest_v"),("locked","last_loaded_v")]:
        mutation=d.copy()
        mutation[["y1",hidden]]=1e12
        for kind in ("linear","tree","fixed"):
            np.testing.assert_array_equal(features(d,mode,kind),features(mutation,mode,kind))
        np.testing.assert_array_equal(design(d,mode),design(mutation,mode))
    for period in (0,1,8):
        input_before=history(d,period)
        mutation=d.copy()
        used=np.arange(len(d))%period==0 if period else np.zeros(len(d),bool)
        mutation.loc[used,"first_rest_v"]=-1e12
        mutation.loc[~used,"last_loaded_v"]=1e12
        mutation["y1"]=-1e12
        np.testing.assert_array_equal(input_before,history(mutation,period))
        mutation.loc[18:,"anchor_v"]=-100
        np.testing.assert_array_equal(input_before[:18],history(mutation,period)[:18])
        np.testing.assert_array_equal(input_before[:18],history(d.iloc[:18],period))

def causal_neural():
    from unittest.mock import patch
    from long_model import data_block
    from world import advance
    for system in ("burgers","reaction"):
        calls=0
        def disturbed(*args):
            nonlocal calls
            calls+=1
            state=advance(*args)
            return state if calls<=15 else state+.005
        ids=np.array([126001,126002])
        clean=data_block(system,"test",ids)
        with patch("long_model.advance",side_effect=disturbed):
            changed=data_block(system,"test",ids)
        for name in ("past","slope","plans","hidden","ids"):
            np.testing.assert_array_equal(clean[name],changed[name])
        assert np.max(abs(clean["target"]-changed["target"]))>.01

def learning():
    records=pd.read_csv(OUT/"training.csv")
    with tarfile.open(OUT/"training.tar.gz") as f:
        for r in records.itertuples(index=False):
            for name,expected in [("best.pt",r.checkpoint_sha256),("curve.csv",r.curve_sha256)]:
                with f.extractfile(r.run+"/"+name) as stream:
                    assert hashlib.file_digest(stream,"sha256").hexdigest()==expected
            assert r.epochs==90 and r.best_val<r.first_val
    assert len(records)==20 and len(set(records.run))==20
    q=pd.read_csv(OUT/"long_summary.csv")
    for (system,split),t in q.groupby(["system","split"]):
        t=t.set_index(["method","metric"])
        assert t.loc[("contrast","sustain_crossed_minus_plain"),"hi"]<0 and t.loc[("contrast","sustain_crossed_minus_joint"),"lo"]>0
        assert t.loc[("contrast","sustain_crossed_minus_shuffled_slope"),"hi"]<0
        assert t.loc[("plain","interaction"),"lo"]<0<t.loc[("plain","interaction"),"hi"]
        assert t.loc[("contrast","interaction"),"hi"]<0
    return int(records.updates.sum())

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--new-timings",action="store_true",help="Allow real deadline fallbacks when rerunning on a different machine.")
    exact_reference=not parser.parse_args().new_timings
    causal()
    causal_neural()
    controls=audit_control(exact_reference)
    cells,signed=audit_measurements()
    updates=learning()
    frozen=json.loads((OUT/"frozen_replay.json").read_text())
    assert len(frozen)==3 and all(r["bitwise_equal_parsed_columns"] for r in frozen)
    for r in frozen:
        current=pd.read_csv(OUT/r["file"]).drop(columns=r["excluded_wall_clock"])
        if exact_reference or r["run"]!="control" or current.timeouts.sum()==0:
            assert numeric_digest(current)==r["canonical_sha256"],r["file"]
    audit=dict(controls=controls,grid_resolution=grid_sensitivity(),measured=cells,signed_counts=signed,
               masked_and_future_field_poisoning="VERIFIED battery deployment covariates and neural inputs under future-plant intervention",
               executed_action_replay=24576, independent_frozen_replays=frozen,additional_neural_updates=updates,
               direct_gru_general_interaction="FAILED",superiority_to_joint_filter="FAILED",
               replicated_two_decision_benefit_across_both_families="FAILED",universal_control_advantage="UNSUPPORTED",
               external_lab_replication="NOT_RUN",hardware_control="NOT_RUN",gpu="BLOCKED")
    (OUT/"evidence_audit.json").write_text(json.dumps(audit,indent=2))
    print("Verified the paired episode and cell endpoints, frozen reruns, causal inputs and 20 checkpoint hashes.")

if __name__=="__main__":
    main()

