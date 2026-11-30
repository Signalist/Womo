"""Re-score each stored sequence through fresh Gymnasium reset and step calls."""
import json
import numpy as np
import pandas as pd

from matched_control import OUT
from pendulum_model import environment, scenario


def main():
    data=pd.read_csv(OUT/"pendulum_control.csv.gz")
    env=environment()
    worst=0.
    for row in data.itertuples(index=False):
        prefix,_=scenario(row.id)
        env.reset(seed=row.id)
        for action in prefix:
            env.step(np.array([action],dtype=np.float32))
        J=0.
        for torque in np.repeat(json.loads(row.actions),4):
            _,reward,term,trunc,_=env.step(np.array([torque],dtype=np.float32))
            assert not term and not trunc
            J-=reward
        worst=max(worst,abs(J-row.J))
    env.close()
    assert worst<1e-9 and len(data)==10240
    (OUT/"pendulum_native_replay.json").write_text(json.dumps(dict(executions=len(data),max_error=worst),indent=2)+"\n")


if __name__=="__main__":main()
