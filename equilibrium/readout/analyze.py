"""Aggregate actual purchases, costs, and represented orientations by rock and threshold."""
import json
import platform
import sys
from collections import Counter
import numpy as np
import scipy
import skfem
from model import ARMS, HERE, POSITIONS, THRESHOLDS, darcy, save

def summarize(rows,threshold=None):
    counts = dict(n=0,nominal=0,member=0,yes=0,request_bytes=0,reply_bytes=0)
    times = Counter()
    for rec,calib,startup,setup in rows:
        _, t, _, verdict, path, sent, reply, online, _, nominal, member, reduction = rec
        if threshold is not None and t!=threshold:
            continue
        fixed = calib+startup+setup['signatures_s']
        times.update(dict(calibration=calib,service_start=startup,
                          signatures=setup['signatures_s'],one_tree=setup['thresholds_s'][t],
                          all_trees=sum(setup['thresholds_s']),online=online,
                          nominal=nominal,member=member,reduction=reduction,
                          socket_client_and_unattributed=online-nominal-member-reduction,
                          cold=fixed+setup['thresholds_s'][t]+online,
                          reused40=(fixed+sum(setup['thresholds_s']))/40+online))
        counts['n']+=1
        counts['nominal']+=1
        counts['member']+=len(path)
        counts['yes']+=verdict
        counts['request_bytes']+=sent
        counts['reply_bytes']+=reply
    return dict(**counts,mean_ms={k:v*1000/counts['n'] for k,v in times.items()})

def main():
    dev = json.loads((HERE/'development.json').read_text())
    pred = json.loads((HERE/'predictions.json').read_text())
    dep = json.loads((HERE/'deployments.json').read_text())
    geometry = {}
    for i,w,_ in dev['aggregate']:
        mask = np.zeros((16,16),bool)
        mask.ravel()[list(POSITIONS[i])]=True
        distinct = len({darcy.transform(mask,g).tobytes() for g in range(8)})
        bucket = geometry.setdefault(distinct,[0,0])
        bucket[0]+=1
        bucket[1]+=int(w==0)
    groups = {}
    for core in ('berea','bei'):
        for law in ('solid','pore'):
            arms = {}
            idx = [i for i,r in enumerate(dep['rows']) if r['core']==core and r['law']==law]
            for arm in ARMS:
                rows = [(r,d['calibration_s'],d['startup_s'],d['mode_setup'][arm])
                        for i in idx for d in [dep['rows'][i]] for r in d['records'] if r[2]==arm]
                by_thresh = [summarize(rows,t) for t in range(5)]
                for t,res in enumerate(by_thresh):
                    depths = [pred['rows'][i]['modes'][arm]['worst'][t] for i in idx]
                    res['max_depth_histogram'] = [depths.count(d) for d in (0,1,2)]
                z = summarize(rows)
                section_class = [pred['rows'][i]['modes'][arm]['classes'] for i in idx]
                z.update(by_threshold=by_thresh,signature_classes_per_section=dict(Counter(section_class)))
                arms[arm]=z
            groups[core+'_'+law]=arms
    info = dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                scikit_fem=skfem.__version__,architecture=platform.machine(),platform=platform.system(),
                numerical_threads=1,seed=209503)
    result = dict(groups=groups, geometry=geometry,environment=info, thresholds=THRESHOLDS,
                  max_audit_error=max(r['audit_max_error'] for r in dep['rows']),
                  n_member=sum(len(x[4]) for r in dep['rows'] for x in r['records']),
                  n_nominal=sum(len(r['records']) for r in dep['rows']),
                  n_calibration=9*len(dep['rows']),n_forecast_calibration=9*len(pred['rows']),
                  n_audit=24*len(dep['rows']))
    save('statistics.json',result)
    for key,arms in groups.items():
        print(key,[(a,r['member'],round(r['mean_ms']['cold'],3),round(r['mean_ms']['reused40'],3),
                    r['signature_classes_per_section']) for a,r in arms.items()])
    print('geometry',geometry,'audit',result['max_audit_error'])

if __name__=='__main__':
    main()
