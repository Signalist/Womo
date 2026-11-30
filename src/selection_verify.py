"""Compare coefficients of physical error and locked choices across two complete flow evaluations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from wake_stats import OUT
from selection_data import SCENES


def verify(other):
    report = {}
    identifiers = ["split","sim","start","window","model","branch","phase","audit","refresh","count","re","setting"]
    for scene in SCENES:
        scene_report = {}
        for split in ("cal","test"):
            name = f"{scene}_selection_{split}.csv.gz"
            frames = [pd.read_csv(folder/name).sort_values(identifiers).reset_index(drop=True)
                      for folder in (OUT, other/OUT)]
            a, b = frames
            pd.testing.assert_frame_equal(a[identifiers], b[identifiers], check_exact=True)
            np.testing.assert_array_equal(a[["true_v2","energy"]], b[["true_v2","energy"]])
            rmse = np.abs(np.sqrt(a.sse / a["count"]) - np.sqrt(b.sse / b["count"])).max()
            moment = np.abs(np.sqrt(a.pred_v2) - np.sqrt(b.pred_v2)).max()
            assert max(rmse, moment) < 1e-6, (scene,split,rmse,moment)
            scene_report[split] = dict(phase_records=len(a),max_rmse_difference=float(rmse),
                                       max_rms_transverse_velocity_difference=float(moment))
        locks=[json.loads((folder/f"{scene}_selection_lock.json").read_text()) for folder in (OUT, other/OUT)]
        assert locks[0]["choices"] == locks[1]["choices"]
        report[scene] = dict(**scene_report, identical_locked_choices=True)
    for name in ("forcing_menu_decisions.csv", "foil_selection_contrasts.csv"):
        a,b=[pd.read_csv(folder/name) for folder in (OUT, other/OUT)]
        pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-6,atol=1e-8)
    (OUT/"selection_reproduction.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fresh_root", type=Path)
    verify(p.parse_args().fresh_root)
