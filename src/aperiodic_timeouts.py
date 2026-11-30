"""Preserve the timed-out outcomes, then rerun their complete episode pairs in isolation."""
import pandas as pd
from matched_aperiodic import evaluate
from matched_control import OUT


def main():
    primary = pd.read_csv(OUT / "aperiodic.csv.gz")
    keys = ["split","system","id","order","layout","policy"]
    timed = primary.loc[primary.timeouts>0,["split","system","id"]].drop_duplicates()
    records = []
    for split,system,i in timed.itertuples(index=False,name=None):
        fresh = pd.DataFrame(evaluate((split,system,[i])))
        old = primary.query("split==@split and system==@system and id==@i")
        comparison = old.merge(fresh,on=keys,suffixes=("_original","_repeat"),validate="one_to_one")
        records.append(comparison)
    cols = keys + [key+suffix for key in ("timeouts","actions","J","peak_ms") for suffix in ("_original","_repeat")]
    table=pd.concat(records,ignore_index=True)[cols] if records else pd.DataFrame(columns=cols)
    table.to_csv(OUT/"aperiodic_timeout_repeats.csv",index=False)


if __name__=="__main__":
    main()
