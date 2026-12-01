"""Separate uncertainty about the sparse pilot from uncertainty about deployment risk."""
import numpy as np
import pandas as pd
from selection_rules import inputs,scores
from wake_stats import OUT


def by_condition(stage):
    s = scores(pd.read_csv(inputs("foil",stage)),stage=="cal")
    w = s.pivot(index=["re","sim","window","model"],columns="branch",values="mse")
    w["absolute"] = w.S-w.O
    w["fractional"] = w.absolute/w.S
    return w.groupby(["re","sim","model"]).mean().groupby(["re","model"]).mean()


def main():
    cal,test = map(by_condition,("cal","test"))
    models = list(cal.index.unique("model").sort_values())
    def matrix(frame,key):
        return frame[key].unstack("model")[models].to_numpy()
    rng = np.random.default_rng(74032)
    def weights(n):
        return rng.multinomial(n,np.ones(n)/n,size=60000)/n
    wc,wt = weights(len(cal.index.unique("re"))),weights(len(test.index.unique("re")))
    # First row always represents the original equal-weight panel.
    wc = np.vstack([np.full(wc.shape[1],1/wc.shape[1]),wc])
    wt = np.vstack([np.full(wt.shape[1],1/wt.shape[1]),wt])
    c = {k:wc@matrix(cal,k) for k in ("B","O","absolute","fractional")}
    t = {k:wt@matrix(test,k) for k in ("B","O")}
    picks = {k:(np.argmax if k in ("absolute","fractional") else np.argmin)(v,axis=1) for k,v in c.items()}
    position = np.arange(len(wc))
    results,selections = [],[]
    def save(endpoint,values):
        lo,hi = np.quantile(values[1:],[.025,.975])
        results.append(dict(endpoint=endpoint,estimate=values[0],lower=lo,upper=hi))
    for name,pick in picks.items():
        for j,m in enumerate(models):
            selections.append(dict(rule=name,model=m,bootstrap_count=int(np.sum(pick[1:]==j)),draws=60000))
        if name in ("absolute","fractional"):
            save(f"{name}_risk_ratio",t["O"][position,pick]/t["O"][position,picks["O"]])
    pilot_blind = c["B"][position,picks["B"]]
    pilot_read = c["O"][position,picks["O"]]
    blind = t["B"][position,picks["B"]]
    measured = t["O"][position,picks["O"]]
    save("break_even_test_mse",blind-measured)
    save("break_even_test_fraction",(blind-measured)/blind)
    save("break_even_cal_fraction",(pilot_blind-pilot_read)/pilot_blind)
    for fraction in (0,.01):
        toll = pilot_blind*fraction
        acquire = pilot_read+toll<pilot_blind
        save(f"measured_minus_blind_with_cost_{fraction}",measured+toll-blind)
        save(f"locked_choice_minus_blind_with_cost_{fraction}",np.where(acquire,measured+toll-blind,0))
        selections.append(dict(rule=f"activate_at_{fraction}",model="activate",bootstrap_count=int(acquire[1:].sum()),draws=60000))
    pd.DataFrame(results).to_csv(OUT/"foil_reselection.csv",index=False)
    pd.DataFrame(selections).to_csv(OUT/"foil_reselection_choices.csv",index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__=="__main__":
    main()
