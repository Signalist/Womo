"""Compare a clean run of the solver confirmation and measured-input forecast to the saved rows."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

DEST = Path("results/extension")
def numeric_digest(df):
    return hashlib.sha256(df.to_csv(index=False, float_format="%.14g").encode()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("feedback_export", type=Path)
    parser.add_argument("battery_export", type=Path)
    args = parser.parse_args()
    rows = []
    for kind,export,name,remove,revision in (
        ("control", args.feedback_export, "feedback_confirm.csv", ["mean_ms","peak_ms"], "b3c4caf"),
        ("measured", args.battery_export, "battery_room_predictions.csv.gz", [], "97eb991"),
        ("measured", args.battery_export, "battery_hot_predictions.csv.gz", [], "97eb991")):
        df = pd.read_csv(DEST / name).drop(columns=remove)
        fresh = pd.read_csv(export / DEST / name).drop(columns=remove)
        pd.testing.assert_frame_equal(df,fresh,check_exact=True)
        rows.append(dict(run=kind,file=name,freeze=revision,rows=len(df),
                         canonical_sha256=numeric_digest(df),bitwise_equal_parsed_columns=True,
                         excluded_wall_clock=remove))
    (DEST/"frozen_replay.json").write_text(json.dumps(rows,indent=2))

if __name__ == "__main__":
    main()

