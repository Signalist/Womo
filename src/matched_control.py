"""Exact finite-alphabet planning with matched open-loop words and causal recourse."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from feedback import DEADLINE, ENERGY_WEIGHT, plant_step
from observer import Filter, Physics
from world import DT, N, SYSTEMS, forcing, grid, parameters

ALPHABET = np.linspace(-1., 1., 5)
BLOCK = 4
BLOCKS = 4
SPLITS = {"pilot": (149000, 12), "fd": (150000, 512), "spectral": (152000, 512)}
OUT = Path("results/icml")


class PhysicalPlanner(Physics):
    @staticmethod
    def decode(state):
        return state[:, :-1]


def optimal_word(model, estimate, target, blocks):
    """Evaluate a prefix tree. Ordering of leaves is lexicographic."""
    states = estimate.copy()
    costs = np.zeros(1)
    for _ in range(blocks):
        actions = np.tile(ALPHABET, len(states))
        states = np.repeat(states, len(ALPHABET), axis=0)
        costs = np.repeat(costs, len(ALPHABET))
        for _ in range(BLOCK):
            states = model.step(states, actions)
            error = np.mean((model.decode(states) - target) ** 2, axis=1)
            costs += DT * (error + ENERGY_WEIGHT * actions**2)
    totals = costs + error
    winner = int(np.argmin(totals))
    digits = np.unravel_index(winner, (len(ALPHABET),) * blocks)
    return ALPHABET[np.asarray(digits)], float(totals[winner])


def bank_orders(episode, spectral):
    t = np.arange(16)
    mid = np.random.default_rng([3483, episode]).permutation(np.repeat([0, 1], 7))
    return {"locked": t % 2, "crossed": ((t + (0 if spectral else 1)) // 2) % 2,
            "random": np.r_[0, mid, 1]}


def execute(policy, model, initial_filter, plant, scenario, target, last_action):
    system, spectral, gain, masks, noise = scenario
    filt = deepcopy(initial_filter)
    state = plant.copy()
    actions, durations, proposed = [], [], []
    pending = np.full(BLOCKS, last_action)
    error = integral = 0.
    timeouts = 0
    for k in range(BLOCK * BLOCKS):
        tick = perf_counter()
        if k:
            previous = np.array([actions[-1]])
            if policy == "observed":
                bank = masks[0, 15 + k:16 + k]
                values = state[:, 0, ::state.shape[-1]//N] + noise[15+k]
                filt.update(np.where(bank, values, 0.), bank, previous)
            elif policy == "self":
                filt.update_self(masks[0, 15 + k:16 + k], previous)
            else:
                filt.x = model.step(filt.x, previous)
        block, offset = divmod(k, BLOCK)
        if offset == 0:
            word, _ = optimal_word(model, filt.x, target, BLOCKS-block)
            seconds = perf_counter() - tick
            durations.append(seconds)
            proposed.append(word.tolist())
            if seconds > DEADLINE:
                timeouts += 1
            elif policy != "commit" or block == 0:
                pending[block:] = word
        action = pending[block]
        actions.append(float(action))
        state = plant_step(state, np.array([action]), gain, system, spectral)
        error = np.mean((state[..., ::state.shape[-1]//N].reshape(1,-1)-target)**2)
        integral += DT * (error + ENERGY_WEIGHT * action**2)
    return dict(policy=policy, J=integral+error, energy=DT*np.dot(actions,actions),
                terminal=error, timeouts=timeouts, peak_ms=1000*max(durations),
                actions=json.dumps(actions[::BLOCK]), proposed=json.dumps(proposed))


def episode(system, split, i, model, factory, prefix_order=None, layouts=None,
            policies=("commit", "blind", "observed")):
    spectral = split != "fd"
    n = 96 if spectral else 128
    x, commands, g, masks, noise, _, _ = parameters(i, system, n, "fixed")
    if prefix_order is not None:
        commands = commands.copy()
        commands[:15] = commands[prefix_order]
    physical = x[None]
    readings = []
    for k in range(16):
        readings.append(physical[:,0,::n//N].copy() + noise[k])
        if k < 15:
            physical = plant_step(physical, commands[k:k+1], g[:1], system, spectral)
    sign = np.random.default_rng([613,i]).choice([-1.,1.])
    target = np.zeros_like(physical[...,::n//N])
    target[:,0] = sign*.55*forcing(grid(N))
    scenario = (system, spectral, g[:1], masks, noise)
    rows = []
    for layout, order in bank_orders(i, spectral).items():
        if layouts is not None and layout not in layouts:
            continue
        filt = factory()
        for k, index in enumerate(order):
            bank = masks[0,index:index+1]
            filt.update(np.where(bank, readings[k], 0.), bank, commands[k-1:k] if k else None)
        for policy in policies:
            r = execute(policy, model, filt, physical, scenario, target.reshape(1,-1), commands[14])
            rows.append(dict(system=system, split=split, id=i, layout=layout, **r))
    return rows


def batch(job):
    system, split, ids = job
    cfg = json.loads(Path("configs/selected.json").read_text())[system]["joint"]
    model = PhysicalPlanner(system)
    factory = lambda: Filter(model, 1, "joint", **cfg)
    return [row for i in ids for row in episode(system, split, int(i), model, factory)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    start, count = SPLITS[args.split]
    jobs = [(s,args.split,ids) for s in SYSTEMS
            for ids in np.array_split(np.arange(start, start+count), min(24,count))]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(row for rows in pool.map(batch,jobs) for row in rows)
    OUT.mkdir(parents=True,exist_ok=True)
    table.to_csv(OUT/f"matched_{args.split}.csv.gz", index=False, compression=dict(method="gzip",mtime=0))
    print(table.groupby(["system","policy","layout"]).J.mean().unstack(), flush=True)
    print("timeouts",int(table.timeouts.sum()),"max_ms",table.peak_ms.max(),flush=True)

if __name__ == "__main__":
    main()
