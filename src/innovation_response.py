"""Paired signed-response forecasts from the same fresh prefixes used for control."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from branches import mse
from feedback import plant_step
from innovation_control import COUNT, FRESH
from matched_control import OUT, PhysicalPlanner, bank_orders
from matched_neural_control import NeuralFilter, NeuralPlanner, SEEDS
from observer import Filter
from world import N, SYSTEMS, parameters


def study(job):
    split, system = job
    spectral = split == "spectral"
    resolution = 96 if spectral else 128
    ids = np.arange(FRESH[split], FRESH[split]+COUNT)
    x, commands, gains, masks, noise = [np.stack(col) for col in
        zip(*(parameters(int(i),system,resolution,"fixed")[:5] for i in ids))]
    gain = gains[:,0]
    physics = PhysicalPlanner(system)
    cfg = json.loads(Path("configs/selected.json").read_text())[system]["joint"]
    models = [("physical",0,physics)] + [("neural",s,NeuralPlanner(system,s)) for s in SEEDS]
    readings = []
    for k in range(16):
        readings.append(x[:,0,::resolution//N].copy()+noise[:,k])
        if k<15:
            x = plant_step(x,commands[:,k],gain,system,spectral)
    endpoints = []
    for sign in (-1.,1.):
        plant = x.copy()
        u = np.full(COUNT, sign)
        for _ in range(16):
            plant = plant_step(plant,u,gain,system,spectral)
        endpoints.append(plant[...,::resolution//N])
    truth = (endpoints[1]-endpoints[0])/2
    hidden = ~masks[:,0,:16].any(1)
    assert np.all(hidden.sum(1) == N-8)
    rows = []
    for layout in ("locked","crossed"):
        order = bank_orders(int(ids[0]),spectral)[layout]
        for name,seed,model in models:
            if name=="physical":
                filt=Filter(model,COUNT,"joint",**cfg)
            else:
                filt=NeuralFilter(model)
                filt.x=np.repeat(filt.x,COUNT,axis=0)
            for k,bank in enumerate(order):
                mask=masks[:,0,bank]
                filt.update(np.where(mask,readings[k],0.),mask,commands[:,k-1] if k else None)
            predicted=[]
            for sign in (-1.,1.):
                state=filt.x.copy()
                for _ in range(16):
                    state=model.step(state,np.full(COUNT,sign))
                predicted.append(model.decode(state).reshape(COUNT,-1,N))
            error=mse((predicted[1]-predicted[0])/2-truth,hidden)
            rows.extend(dict(split=split,system=system,id=i,model=name,seed=seed,layout=layout,
                             response_mse=value) for i,value in zip(ids,error))
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as pool:
        table=pd.DataFrame(row for batch in pool.map(study,product(FRESH,SYSTEMS)) for row in batch)
    table.to_csv(OUT/"innovation_response.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
