"""Replay paired-moment audits for forecasts of unmeasured phantom voltages."""
import argparse
import csv
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.linalg import helmert

from native_risk import solve_capped
from native_triplet import A, BASIS, CHOICES, FLOOR, design_cost, floored

LOCK = Path("configs/icml/native_eit.json")
DATA = Path("data/packet_value/native_eit")
OUT = Path("results/icml")
BALANCE = helmert(16)
MTH = ("independent", "audit", "choice", "capped_audit", "capped_choice", "direct", "prefix",
       "full_audit", "oracle", "pilot_fixed")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def get_archive(spec):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA/spec["file"]
    if not path.is_file():
        urls = [
            f"https://zenodo.org/records/{spec['id']}/files/{spec['file']}?download=1",
            f"https://zenodo.org/api/records/{spec['id']}/files/{spec['file']}/content",
        ]
        for url in urls:
            try:
                with urlopen(url,timeout=45) as response:
                    payload = response.read()
                if sha256(payload).hexdigest()==spec["sha256"]:
                    temp = path.with_suffix(".part")
                    temp.write_bytes(payload)
                    temp.replace(path)
                    break
            except OSError:
                continue
    if not path.is_file() or digest(path)!=spec["sha256"]:
        raise ValueError(f"The published archive for {spec['id']} does not match its lock.")
    return path


def raw_case(archive, instrument, name):
    if instrument=="kit4":
        member = f"data_mat_files/datamat_{name}.mat"
        payload = archive.read(member)
        case = loadmat(BytesIO(payload))
        assert case["CurrentPattern"].shape==case["Uel"].shape==(16,79)
        current = case["CurrentPattern"][:,64:]
        reads = case["Uel"][:,64:]
        measure = case["MeasPattern"].T@BALANCE.T
        voltage = np.linalg.lstsq(measure,reads,rcond=None)[0]
        residual = np.linalg.norm((measure@voltage)-reads)/np.linalg.norm(reads)
    else:
        member = f"torso_datas/torso{name}.mat"
        payload = archive.read(member)
        case = loadmat(BytesIO(payload))
        assert case["CurrentPattern"].shape==case["Umeas"].shape==(16,15)
        current = np.roll(case["CurrentPattern"],8,axis=0)
        reads = np.roll(case["Umeas"],8,axis=0)
        voltage = BALANCE@reads
        residual = 0.
    assert np.isfinite(current).all() and np.isfinite(voltage).all()
    norm = np.linalg.norm(current,axis=0)
    np.testing.assert_allclose(current.sum(axis=0)/norm,0.,atol=1e-12,rtol=0.)
    orientation = np.sign(current[np.argmax(np.abs(current),axis=0),np.arange(15)])/norm
    x = (BALANCE@current)*orientation
    y = voltage*orientation
    assert np.linalg.matrix_rank(x)==15
    return x,y,sha256(payload).hexdigest(),float(residual)


def sym(mat):
    return (mat+mat.T)/2.


def neutral_response(cases):
    x = np.concatenate([case[0] for case in cases],axis=1)
    y = np.concatenate([case[1] for case in cases],axis=1)
    values,vectors = np.linalg.eigh(x@x.T)
    rhs = vectors.T@(y@x.T)@vectors
    response = sym(vectors@((rhs+rhs.T)/(values[:,None]+values))@vectors.T)
    if np.linalg.eigvalsh(response)[0]<=0.:
        raise ValueError("The fitted neutral response is not positive.")
    return response


def forecast(x, prefix, reading, neutral, damping):
    # The only measured input is the fixed prefix. Held-out voltages are absent.
    x0 = x[:,prefix]
    baseline = neutral@x0
    factor = float(np.sum(reading*baseline)/np.sum(baseline**2))
    matrix = factor*neutral
    q,r = np.linalg.qr(x0,mode="reduced")
    observed = np.linalg.solve(r.T,reading.T).T
    update = observed-matrix@q
    core = sym(q.T@update)
    update += q@(core-q.T@update)
    secant = update@q.T+q@update.T-q@core@q.T
    eig,basis = np.linalg.eigh(core)
    ridge = damping*np.trace(q.T@neutral@q)/len(prefix)
    inverse = (basis*(eig/(eig**2+ridge**2)))@basis.T
    low_rank = update@inverse@update.T
    scale = float(np.sqrt(np.mean((BALANCE.T@reading)**2)))
    forecasts = np.stack([matrix@x,(matrix+secant)@x,(matrix+low_rank)@x],axis=-1)/scale
    return forecasts,scale


def coordinates(values):
    return (BALANCE.T@values).T


def pilot_operators(archive, conf, neutral):
    operators, pilot_losses = [], []
    reserve = conf["heldout"]
    for name in conf["kit4"]["pilot"]:
        x,y,_,_ = raw_case(archive,"kit4",name)
        issued,scale = forecast(x,conf["prefix"],y[:,conf["prefix"]],neutral,conf["relative_damping"])
        operators.append(np.linalg.solve(x.T,(y/scale-issued[...,0]).T).T)
        delta = y[:,reserve,None]/scale-issued[:,reserve]
        pilot_losses.append(np.sum(delta**2,axis=(0,1))/(16*len(reserve)))
    mean_losses = np.mean(pilot_losses,axis=0)
    return np.stack(operators),int(np.argmin(mean_losses)),mean_losses.tolist()


def costs(losses, winners):
    return losses[winners]-losses.min()


def direct_selector(analogs, scores, residual):
    mean = analogs.mean(axis=0)
    features = analogs-mean
    baseline = scores.mean(axis=0)
    centered_scores = scores-baseline
    ridge = .01*max(1e-15,float(np.mean(features**2)))*len(analogs)
    penalty = features@features.T+ridge*np.eye(len(analogs))
    return int(np.argmin(baseline+(residual-mean)@features.T@np.linalg.solve(penalty,centered_scores)))


def design(x, issued, pilot, config):
    groups = np.asarray(config["audit"])
    masks = groups[np.arange(3),CHOICES]
    aud = groups.ravel()
    future = np.asarray(config["heldout"])
    hypothesis = np.stack([coordinates(matrix@x) for matrix in pilot])
    predicted = np.stack([coordinates(issued[...,i]) for i in range(3)],axis=-1)
    center = predicted[...,0]
    measured_hypotheses = center+hypothesis
    hypo_squared = (measured_hypotheses[...,None]-predicted)**2
    full_early = hypo_squared[:,aud].mean(axis=(1,2))
    full_late = hypo_squared[:,future].mean(axis=(1,2))
    coef = (-2.*(predicted@BASIS))/(len(aud)*16)
    known = ((center[...,None]-predicted)[aud]**2).mean(axis=(0,1))@BASIS
    hypothetical_parts = np.einsum("kdi,dio->kdo",hypothesis,coef)
    energy = np.mean(np.sum(hypothetical_parts**2,axis=2),axis=0)
    probabilities = np.stack([floored(energy[ids],FLOOR) for ids in groups])
    marginals = probabilities[np.arange(3),CHOICES]
    p = marginals.prod(axis=1)
    analog_scores = known+np.sum(hypothetical_parts[:,masks]/marginals[...,None],axis=2)
    choices = np.argmin(analog_scores@BASIS.T,axis=2)
    losses_a = np.stack([costs(a,choice) for a,choice in zip(full_early,choices,strict=True)]).mean(axis=0)
    losses_d = np.stack([costs(b,choice) for b,choice in zip(full_late,choices,strict=True)]).mean(axis=0)
    laws = np.stack([p,design_cost(losses_a,p)[0],design_cost(losses_d,p)[0],
                     solve_capped(losses_a,p,config["cap"])[0],solve_capped(losses_d,p,config["cap"])[0]])
    return laws, masks, marginals, predicted, coef, known, hypothesis, full_late, aud, future


def score(x,y,neutral,pilot,config,fixed_model):
    prefix = config["prefix"]
    issued,scale = forecast(x,prefix,y[:,prefix],neutral,config["relative_damping"])
    laws,masks,marginals,predicted,coef,known,analog,analog_late,aud,future = design(x,issued,pilot,config)
    # Only here are audited and reserved voltages used, to evaluate fixed rules.
    target = coordinates(y/scale)
    residual = target-predicted[...,0]
    squared = (target[...,None]-predicted)**2
    audit = squared[aud].mean(axis=(0,1))
    later = squared[future].mean(axis=(0,1))
    scored = known+np.einsum("sdi,sdio->so",residual[masks]/marginals[...,None],coef[masks])
    direct_squared = squared[masks]-((predicted[...,0,None]-predicted)[masks])**2
    direct_score = known+(direct_squared/marginals[...,None,None]).sum(axis=(1,2))@BASIS/(len(aud)*16)
    np.testing.assert_allclose(scored,direct_score,rtol=1e-9,atol=1e-11)
    winners = np.argmin(scored@BASIS.T,axis=1)
    full_winner = int(np.argmin(audit))
    a_loss,d_loss = costs(audit,winners),costs(later,winners)
    p = laws[0]
    oracle = design_cost(d_loss,p)[0]
    mask_data = residual[masks].reshape(len(masks),-1)
    analog_data = analog[:,masks].reshape(len(analog),len(masks),-1)
    direct = np.array([direct_selector(features,analog_late,values)
                       for features,values in zip(analog_data.transpose(1,0,2),mask_data,strict=True)])
    prefix_winner = int(np.argmin(analog_late.mean(axis=0)))
    vectors = dict(
        regret_audit=[*(laws@a_loss),p@costs(audit,direct),audit[prefix_winner]-audit.min(),0.,oracle@a_loss,
                      audit[fixed_model]-audit.min()],
        regret_later=[*(laws@d_loss),p@costs(later,direct),later[prefix_winner]-later.min(),
                      later[full_winner]-later.min(),oracle@d_loss,later[fixed_model]-later.min()],
        mse_later=[*(laws@later[winners]),p@later[direct],later[prefix_winner],
                   later[full_winner],oracle@later[winners],later[fixed_model]],
    )
    results = {f"{key}_{method}":float(value) for key,vector in vectors.items()
               for method,value in zip(MTH,vector,strict=True)}
    err = scored-audit@BASIS
    max_bias = float(np.max(np.abs(laws@scored-audit@BASIS)))
    max_cov = float(np.max(np.abs(np.einsum("ks,si,sj->kij",laws-p,err,err))))
    max_pair = float(np.max(np.abs((laws-p)@A.T)))
    np.testing.assert_array_less([max_bias,max_cov,max_pair],[1e-10,1e-10,2e-12])
    max_cap = float((laws[3:]/p).max())
    assert max_cap<config["cap"]+1e-10
    return {**results,"max_bias":max_bias,"max_covariance":max_cov,"max_pair":max_pair,"max_capped_ratio":max_cap,
            "true_audit_winner":full_winner,"true_reserved_winner":int(np.argmin(later)),
            "choice_law_changed":bool(np.max(np.abs(laws[2]-p))>1e-8)}


def evaluate(config):
    with ZipFile(get_archive(config["kit4"])) as kit, ZipFile(get_archive(config["aalto"])) as torso:
        kit_neutral = neutral_response([raw_case(kit,"kit4",name) for name in config["kit4"]["neutral"]])
        torso_neutral = neutral_response([raw_case(torso,"aalto",name) for name in config["aalto"]["neutral"]])
        pilot,fixed,pilot_losses = pilot_operators(kit,config,kit_neutral)
        rows = []
        for instrument,archive,center in (("kit4",kit,kit_neutral),("aalto",torso,torso_neutral)):
            for name in config[instrument]["targets"]:
                x,y,census,projection = raw_case(archive,instrument,name)
                group = name.split("_")[0] if instrument=="kit4" else name
                row = dict(instrument=instrument,case=name,group=group,source_sha256=census,
                           measurement_projection_mismatch=projection,pilot_fixed_model=fixed,
                           **{f"pilot_mse_{i}":value for i,value in enumerate(pilot_losses)})
                row.update(score(x,y,center,pilot,config,fixed))
                rows.append(row)
    with (OUT/"native_eit_cases.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,config)


def ratio_interval(num,den,draws):
    n = num[draws].mean(axis=1)
    d = den[draws].mean(axis=1)
    if den.mean()<=0.:
        return dict(ratio=None,interval=None)
    finite = d>0.
    values = n[finite]/d[finite]
    return dict(ratio=float(num.mean()/den.mean()),
                interval=np.quantile(values,[.025,.975]).tolist() if len(values) else None,
                undefined_bootstrap_draws=int(np.count_nonzero(~finite)))


def summarize(rows,config):
    keys = [f"{metric}_{model}" for metric in ("regret_audit","regret_later","mse_later") for model in MTH]
    comparisons = {}
    for instrument in ("kit4","aalto"):
        portion = [r for r in rows if r["instrument"]==instrument]
        groups = sorted({r["group"] for r in portion})
        pool = np.stack([np.mean([[float(r[field]) for field in keys]
                                  for r in portion if r["group"]==g],axis=0) for g in groups])
        avg = dict(zip(keys,pool.mean(axis=0).tolist()))
        rng = np.random.default_rng(config["bootstrap_seed"])
        draws = rng.integers(len(groups),size=(50_000,len(groups)))
        outcome = {}
        for metric,other in product(("regret_later","mse_later"),("independent","audit")):
            n,d = [pool[:,keys.index(f"{metric}_{method}")] for method in ("choice",other)]
            outcome[f"{metric}_to_{other}"] = ratio_interval(n,d,draws)

        def passed(result,point):
            return (result["ratio"] is not None and result["interval"] is not None
                    and result["undefined_bootstrap_draws"]==0 and result["ratio"]<=point
                    and result["interval"][-1]<1.)
        primary = all(passed(outcome[f"regret_later_to_{other}"],.98) for other in ("independent","audit"))
        primary = primary and passed(outcome["mse_later_to_independent"],.99)
        secondary = {}
        checks = [("regret_later","audit","independent"), ("mse_later","audit","full_audit"),
                  ("mse_later","audit","pilot_fixed"), ("mse_later","independent","pilot_fixed"),
                  ("mse_later","full_audit","pilot_fixed")]
        for metric,chosen,reference in checks:
            n,d = [pool[:,keys.index(f"{metric}_{method}")] for method in (chosen,reference)]
            draws_absolute = (n-d)[draws].mean(axis=1)
            values = ratio_interval(n,d,draws)
            values["absolute_difference_interval"] = np.quantile(draws_absolute,[.025,.975]).tolist()
            secondary[f"{metric}_{chosen}_to_{reference}"] = values
        compared = pool[:,[keys.index("regret_later_choice"),keys.index("regret_later_independent")]]
        loo = {}
        for i,g in enumerate(groups):
            rest = np.delete(compared,i,axis=0).mean(axis=0)
            loo[g] = float(rest[0]/rest[1]) if rest[1]>0. else None
        changes = {field:max(float(r[field]) for r in portion) for field in portion[0] if field.startswith("max_")}
        comparisons[instrument] = dict(
            cases=len(portion),clusters=len(groups),means=avg,choice_to=outcome,primary_criterion_met=primary,
            leave_one_cluster_out_regret_ratio=loo,numerical=changes,posthoc=secondary,
            reserved_winner_counts=[sum(int(r["true_reserved_winner"])==k for r in portion) for k in range(3)],
            matching_full_audit_and_reserved_choices=sum(
                int(r["true_audit_winner"])==int(r["true_reserved_winner"]) for r in portion))
    result = dict(prefix_drives=3,audit_drives=3,evaluation_only_drives=3,
                  full_audit_drives=9,archives=comparisons,
                  posthoc_fixed_model=int(rows[0]["pilot_fixed_model"]),
                  pilot_candidate_mse=[float(rows[0][f"pilot_mse_{i}"]) for i in range(3)])
    content = json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/"native_eit.json").write_text(content)
    print(content,end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("test","stats"))
    mode = parser.parse_args().mode
    config = json.loads(LOCK.read_text())
    if mode=="test":
        evaluate(config)
    else:
        with (OUT/"native_eit_cases.csv").open() as stream:
            summarize(list(csv.DictReader(stream)),config)


if __name__=="__main__":
    main()
