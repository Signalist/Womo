"""Train the four additional official seeds with the unmodified native trainers."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

SEEDS=(31,32,33,34)
ACTORS=("ppo","gppo")
RUNS=Path("runs/icml/flow_policies")
SOURCE=Path("data/hydro_public").resolve()


def train(job):
    cpu,(seed,actor)=job
    dest=RUNS/actor/f"s{seed}"
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/f"{actor}_DONE").exists():return
    env={**os.environ,"PYTHONPATH":str(SOURCE),"JAX_PLATFORMS":"cpu","JAX_ENABLE_X64":"false"}
    cmd=["taskset","-c",str(cpu),sys.executable,str(SOURCE/f"examples/jax/kolmogorov_gppo/{actor}.py"),
         "--seed",str(seed),"--num-updates","100","--resume","--out-dir",str(dest.resolve())]
    with (dest/"train.log").open("a") as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert (dest/f"{actor}_DONE").is_file()


if __name__=="__main__":
    tasks=[(seed,actor) for seed in SEEDS for actor in ACTORS]
    cpus=sorted(os.sched_getaffinity(0))
    with ThreadPoolExecutor(min(len(cpus),8)) as pool:
        list(pool.map(train,[(cpus[i%len(cpus)],job) for i,job in enumerate(tasks)]))
