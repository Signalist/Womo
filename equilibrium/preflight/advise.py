"""Choose the observation to request before acquiring any displacement field."""
import argparse
import json
from pathlib import Path

import numpy as np
from common import REGIMES, setup
from select_record import select
from service import time_choice


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--maps',type=Path,help='Positive (scenarios, 2*ny*ny) material multipliers in .npy format.')
    sources.add_argument('--demo',choices=REGIMES)
    p.add_argument('--ny',type=int,required=True,help='Even mesh height, row-major raster of width 2*ny.')
    p.add_argument('--seed',type=int,default=96000)
    p.add_argument('--scope',choices=('reuse','fixed'),default='reuse')
    p.add_argument('--objective',choices=('size','time'),default='size')
    p.add_argument('--epsilon',type=float,help='Relative inflation target for either exact-arithmetic endpoint.')
    p.add_argument('--cap-values',type=int)
    p.add_argument('--bandwidth-mib-s',type=float,default=float('inf'))
    p.add_argument('--cpu-allowance-ms',type=float,default=.5)
    p.add_argument('--min-releases',type=int,default=1)
    p.add_argument('--layout-out',type=Path,help='Optional .npy array mapping each element to its regional sum.')
    args = p.parse_args()
    try:
        if args.ny<2 or args.ny%2:
            raise ValueError('ny must be positive and even.')
        if args.maps:
            a = np.load(args.maps,allow_pickle=False)
        else:
            cat,_,_ = setup(args.ny,args.seed,'iid',args.demo)
            assert cat.solves==0
            a = cat.maps
        if (a.ndim!=2 or a.shape[1]!=2*args.ny**2 or a.shape[0]<1 or
            not np.issubdtype(a.dtype,np.number) or np.iscomplexobj(a) or
            not np.all(np.isfinite(a)) or np.min(a)<=0):
            raise ValueError('Expected a finite positive real matrix matching the mesh.')
        if args.objective=='time':
            if args.epsilon is not None or args.cap_values is not None:
                raise ValueError('Use --objective size with --epsilon or --cap-values.')
            choice,_ = time_choice(a,args.ny,args.scope,args.bandwidth_mib_s*1024**2,
                                   args.cpu_allowance_ms/1000,args.min_releases)
        else:
            choice = select(a,args.ny,scope=args.scope,epsilon=args.epsilon,cap=args.cap_values)
        part = choice.layout
        if args.layout_out:
            if choice.kind=='project':
                raise ValueError('The exact target projection has no spatial layout.')
            with args.layout_out.open('wb') as out:
                np.save(out,part.index if part else np.arange(a.shape[1]),allow_pickle=False)
        log_error = part.log_error if part else 0.
        relative_error = float(np.expm1(log_error)) if log_error<np.log(np.finfo(float).max) else None
        print(json.dumps(dict(format=choice.kind,scope=args.scope,values=choice.values,
                              worst_log_endpoint_change=log_error,worst_relative_endpoint_change=relative_error,
                              setup_bytes=8+(len(part.codes) if part else 0),bytes_per_solve=24+8*choice.values,
                              elements=a.shape[1],scenarios=len(a)),allow_nan=False,indent=2))
    except (ValueError,OSError) as e:
        p.error(str(e))


if __name__=='__main__':
    main()
