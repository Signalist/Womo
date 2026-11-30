"""Render the principal forecast and fluid-control tables directly from the paired score summaries."""
import argparse
import pandas as pd
from wake_stats import OUT


def foil():
    df=pd.read_csv(OUT/"foil_selection_decisions.csv").set_index("rule")
    reference=df.loc["absolute_error","hidden_mse"]
    rows=[]
    labels={"absolute_gain":"Absolute gain","fractional_gain":"Fractional gain",
            "absolute_error":"Updated error","choose_restart":"Choice of $B/O$"}
    for key,label in labels.items():
        r=df.loc[key]
        family,regime=r.model.split("-") if r.model!="persistence" else ("persistence","")
        model={"deeponet":"DeepONet","unet":"U-Net","persistence":"Persist."}[family]
        training={"numerical":"sim.","finetune":"tuned","real":"real","":""}[regime]
        rows.append(f"{label} & {training} {model}, {r.branch} & {1e6*r.hidden_mse:.2f} & {r.hidden_mse/reference:.2f}"+r"\\")
    table=r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{Four locked decisions on held-out foil recordings. MSE is multiplied by $10^6$. The last column divides by the updated-error selector's MSE. Each of 14 Reynolds numbers carries equal weight.}
\label{tab:foilchoice}
\begin{tabular}{llrr}\toprule
Audit criterion & Selected option & MSE & Ratio\\\midrule
"""+"\n".join(rows)+r"""
\bottomrule\end{tabular}
\end{table}
"""
    (OUT/"foil_choice_table.tex").write_text(table)


def control():
    contrasts=pd.read_csv(OUT/"long_flow_contrasts.csv").set_index("contrast")
    strata=pd.read_csv(OUT/"long_flow_by_re.csv").pivot(index="contrast",columns="re",values="estimate")
    definitions=[
        ("gppo_minus_ppo_observed","Recipient cost, GPPO $-$ PPO",1),
        ("constant_excess_ppo","Constant excess, PPO (\\%)",100),
        ("constant_excess_gppo","Constant excess, GPPO (\\%)",100),
        ("donor_excess_ppo","Donor excess, PPO (\\%)",100),
        ("donor_excess_gppo","Donor excess, GPPO (\\%)",100),
        ("donor_excess_difference","GPPO $-$ PPO donor excess (pp)",100),
    ]
    rows=[]
    for key,label,factor in definitions:
        r=contrasts.loc[key]
        def fmt(v):
            return f"{factor*v:.4f}" if factor==1 else f"{factor*v:.2f}"
        estimates=" & ".join(fmt(strata.loc[key,re]) for re in (32,40,48))
        rows.append(f"{label} & {estimates} & {fmt(r.estimate)} & [{fmt(r.lower)}, {fmt(r.upper)}]"+r"\\")
    table=r"""\begin{table*}[t]
\centering\small
\caption{Native 96-decision feedback tests on the two released checkpoints. Per-Re entries are descriptive. The pooled estimate weights the three viscosities equally. The adjusted intervals resample the six intact start pairs jointly across viscosities. For each actor, excess is scaled by its own recipient cost.}
\label{tab:longflow}
\begin{tabular}{lrrrrl}\toprule
Contrast & Re 32 & Re 40 & Re 48 & Pooled & Adjusted interval\\\midrule
"""+"\n".join(rows)+r"""
\bottomrule\end{tabular}
\end{table*}
"""
    (OUT/"native_control_table.tex").write_text(table)


def seeds():
    costs = pd.read_csv(OUT/"policy_seed_costs.csv").set_index(["seed","actor"])
    seeds = sorted(costs.index.get_level_values("seed").unique())
    assert seeds == list(range(30,35))
    rows = []
    for seed in seeds:
        ppo, gppo = (costs.loc[(seed,actor)] for actor in ("ppo","gppo"))
        rows.append(f"{seed} & {ppo.observed:.4f} & {gppo.observed:.4f} & {1000*ppo.benefit:.2f} & {1000*gppo.benefit:.2f}" + r"\\")
    body = r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{Native 12-decision results by training seed at $\mathrm{Re}=40$. All ten final policies use the same 12 starts. Reading benefit is donor cost minus recipient cost, in thousandths of a native cost unit. Seed 30 uses published final policies. Seeds 31--34 were trained from scratch.}
\label{tab:seeds}
\begin{tabular}{lrrrr}\toprule
& \multicolumn{2}{c}{Recipient cost} & \multicolumn{2}{c}{Benefit $\times 10^3$}\\
Seed & PPO & GPPO & PPO & GPPO\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}
"""
    (OUT/"seed_cost_table.tex").write_text(body)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes = {"foil": foil, "control": control, "seeds": seeds}
    parser.add_argument("test",choices=modes)
    modes[parser.parse_args().test]()
