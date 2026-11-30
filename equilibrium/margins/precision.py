"""Worst compatible member-probe path over every bounded integer readout error."""
import json
import numpy as np
from service import HERE, HIST, MASKS, SELECTED, THRESHOLDS, darcy, material_at, signature, volume, write

RADII = (0,1,10,100,1000)

def first_collision(values, labels):
    gaps = [abs(int(a)-int(b)) for i,a in enumerate(values) for j,b in enumerate(values)
            if i<j and labels[i]!=labels[j]]
    return None if not gaps else (min(gaps)+1)//2

def event_cases(values,radius):
    points = sorted({int(c)+offset for c in values for offset in (-radius,radius+1)})
    for y in points:
        possible = tuple(i for i,c in enumerate(values) if abs(int(c)-y)<=radius)
        if possible:
            yield y,possible

def worst(values,radius,codes,labels):
    plan = darcy.planner(codes,tuple(labels))
    longest = [-1]*len(values)
    witness = [None]*len(values)
    for y,group in event_cases(values,radius):
        for i in group:
            possible = group
            steps = []
            while (j:=plan(possible)[1]) is not None:
                steps.append(j)
                possible = tuple(h for h in possible if codes[h,j]==codes[i,j])
            assert all(labels[h]==labels[i] for h in possible)
            if len(steps)>longest[i]:
                longest[i] = len(steps)
                witness[i] = [y,steps]
    assert min(longest)>=0
    return longest,witness

def main():
    data = json.loads((HERE/'service.json').read_text())
    rows = []
    replays = []
    nominal = member = 0
    raw = {c:volume(c) for c in ('berea','bei')}
    for r in data['rows']:
        core,section = r['core'],r['section']
        mat,_ = material_at(raw[core],core,section)
        scores = np.array(r['scores'])
        codes = darcy.quantize(scores)
        for arm in ('historical','selected'):
            values = np.array([np.frombuffer(bytes.fromhex(s),dtype='>i4')[-1]
                               for s in r['templates'][arm]],dtype=int)
            for t,target in enumerate(THRESHOLDS):
                labels = scores.max(axis=1)<=target
                outcome = dict(core=core,section=section,threshold=t,arm=arm,
                         id_radius=first_collision(values,range(8)), verdict_radius=first_collision(values,labels),
                         values=values.tolist(), worst_lengths=[])
                for radius in RADII:
                    paths,witnesses = worst(values,radius,codes,labels)
                    outcome['worst_lengths'].append(paths)
                    if radius not in (10,100) or section not in (0,8,16,24,31):
                        continue
                    for g,(y,planned) in enumerate(witnesses):
                        ag = darcy.transform(mat,g)
                        _,en = darcy.solve(ag)
                        nominal += 1
                        sig = signature(arm,en,r['scale'],HIST if arm=='historical' else SELECTED)
                        actual = int(np.frombuffer(sig,dtype='>i4')[-1])
                        assert actual==values[g] and abs(y-actual)<=radius
                        possible = tuple(i for i,c in enumerate(values) if abs(c-y)<=radius)
                        plan = darcy.planner(codes,tuple(labels))
                        steps = []
                        while (j:=plan(possible)[1]) is not None:
                            c,_ = darcy.solve(ag*np.where(MASKS[j],.18,1.))
                            observed = int(darcy.quantize(c/r['scale']))
                            member += 1
                            steps.append([j,observed])
                            possible = tuple(i for i in possible if codes[i,j]==observed)
                        assert [j for j,v in steps]==planned
                        truth = max(r['audited'][g])<=target
                        assert possible and all(labels[i]==truth for i in possible)
                        replays.append([core,section,t,arm,radius,g,actual,y,steps,bool(truth)])
                rows.append(outcome)
    write('precision.json',dict(radii=RADII,rows=rows,replays=replays,nominal=nominal,member=member))

if __name__=='__main__':
    main()
