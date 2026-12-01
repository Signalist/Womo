"""Check sharp count-message alphabets and replay native metadata from raw flags."""

from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from math import comb, prod
import json

import numpy as np

from native_air import FIT as FORECAST, TEST, get_archive, limited, sha, station_bytes
from native_availability import FIT as RATES, OUT, prefix_windows
from native_count_code import decode_count, encode_count, native_count_labels
from native_exchange_weather import model_pair
from native_menu import probabilities
from native_menu_weather import BASIS, MASKS


def choose(n, k):
    return comb(n, k) if 0<=k<=n else 0


def polynomial_at(k, counts):
    """Lagrange interpolation of the reciprocal on a count label's fiber."""
    nodes=[c-1 for c in counts]
    return sum(Fraction(1,c)*prod(Fraction(k-other,node-other)
                                  for other in nodes if other!=node)
               for node,c in zip(nodes,counts))


def unrestricted_table(n,b,counts):
    """Moment-corrected reciprocal multipliers on the sampled positive count."""
    levels=len(counts)
    samples=[polynomial_at(k,counts) for k in range(levels)]
    forward=[]
    for j in range(levels):
        forward.append(samples[0]*Fraction(choose(n-1,j),choose(b-1,j)))
        samples=[y-x for x,y in zip(samples,samples[1:])]
    return [sum(a*choose(k,j) for j,a in enumerate(forward)) for k in range(b)]


def unrestricted():
    max_ratio=Fraction(0)
    seen=[]
    for n,b in [(n,b) for n in range(1,13) for b in range(1,n+1)]+[(18,6)]:
        labels=0
        for start in range(1,n+1,b):
            labels+=1
            counts=list(range(start,min(start+b,n+1)))
            coeff=unrestricted_table(n,b,counts)
            for count in counts:
                law=[Fraction(choose(count-1,k)*choose(n-count,b-1-k),choose(n-1,b-1))
                     for k in range(b)]
                assert sum(p*a for p,a in zip(law,coeff))==Fraction(1,count)
                if (n,b)==(18,6):
                    # Variance for a single available nonzero score contribution.
                    trial=Fraction(n,b)*sum(p*a*a for p,a in zip(law,coeff))-Fraction(1,count**2)
                    exact=Fraction(n-b,b*count**2)
                    ratio=trial/exact
                    if ratio>max_ratio:
                        max_ratio=ratio
                        seen=[count]
                    elif ratio==max_ratio:
                        seen.append(count)
        assert labels==(n+b-1)//b
    return {"architectures":79,"scheduled":18,"queries":6,"positive_count_labels":3,
            "maximum_synthetic_variance_ratio":float(max_ratio),"worst_counts":seen}


def solvable(rows):
    """Exact consistency of integer equations in the symmetrized coefficients."""
    pivots={}
    for equation in rows:
        row=[Fraction(v) for v in equation]
        for column,base in pivots.items():
            if row[column]:
                scale=row[column]
                row=[a-scale*b for a,b in zip(row,base)]
        nonzero=next((j for j,x in enumerate(row[:-1]) if x),None)
        if nonzero is None:
            if row[-1]:
                return False
        else:
            pivots[nonzero]=[v/row[nonzero] for v in row]
    return True


def native():
    tested=0
    for r in (3,4,5):
        for leads in (1,2,3):
            n=2*r*leads
            hidden_own=(r-1)*leads
            rows=[(sum(ks),[ks.count(i) for i in range(leads+1)])
                  for ks in combinations_with_replacement(range(leads+1),r)]
            for lo,hi in combinations(range(1,n+1),2):
                consistent=True
                for a in range(1,leads+1):
                    equations=[[*coef,j] for k,coef in rows for j,N in enumerate((lo,hi))
                               if 0<=N-a-k<=hidden_own]
                    if not solvable(equations):
                        consistent=False
                        break
                assert consistent==(hi-lo>=native_count_labels(r,leads))
                tested+=1
    cells=0
    for count in range(19):
        for local in range(max(count-12,0),min(count,6)+1):
            flags=np.arange(6)<local
            assert decode_count(encode_count(count),flags)==count
            cells+=1
    return {"architectures":9,"exact_count_fiber_pairs":tested,"native_labels":13,"native_bits":4,
            "exact_count_bits":5,"compatible_global_and_sampled_counts":cells}


def raw_replay():
    original=json.loads(FORECAST.read_text())
    calibration=json.loads(RATES.read_text())
    archive=get_archive()
    assert sha(archive)==original["archive_sha256"]==calibration["archive_sha256"]
    inputs=station_bytes(archive)
    diag=[]
    observed=set()
    for site in TEST:
        assert sha(inputs[site])==original["member_sha256"][site]
        record,_,availability,eligible,_=prefix_windows(inputs[site],2,original)
        count=availability.sum(axis=1)
        coded=encode_count(count)
        decoded=decode_count(coded[:,None],availability[:,MASKS])
        expected=np.broadcast_to(count[:,None],decoded.shape)
        np.testing.assert_array_equal(decoded,expected)
        observed.update(count.tolist())
        forecasts=model_pair(record,original["reduced"],original["full"],limited)[:,:18]
        center=forecasts[:,:,2]+original["full"]["moments"]["center"][:18]
        covariance=np.array(original["full"]["moments"]["covariance"])[:18,:18]
        p=probabilities(-forecasts@BASIS/9,covariance)
        incidence=np.array([[j in mask for j in range(18)] for mask in MASKS])
        incl=p@incidence
        measurement=np.where(availability,record.future[:,:18],center)
        loss=(measurement[:,:,None]-forecasts)**2@BASIS
        predicted=((center[:,:,None]-forecasts)**2@BASIS)*np.asarray(calibration["rates"])[:,None]
        # Both schemes use the same observable numerator and differ only in metadata.
        anchor=predicted.sum(axis=1)[:,None,:]
        numerator=anchor+((loss*availability[:,:,None]-predicted)[:,MASKS]/incl[:,MASKS,None]).sum(axis=2)
        keep=count>0
        coded_scores=numerator[keep]/decoded[keep,:,None]
        full_scores=numerator[keep]/count[keep,None,None]
        difference=float(np.max(np.abs(coded_scores-full_scores)))
        assert difference==0
        diag.append({"site":site,"prefix_eligible":eligible,"incomplete_positive_count":int(((count<18)&keep).sum()),
                     "zero_counts":int((~keep).sum()),"local_masks":decoded.size,
                     "maximum_score_discrepancy":difference})
    return {"observed_counts":sorted(observed),"sites":diag,
            "decoded_masks":sum(x["local_masks"] for x in diag)}


def main():
    out={"unrestricted":unrestricted(),"native":native(),"raw_replay":raw_replay()}
    text=json.dumps(out,indent=2,allow_nan=False)+"\n"
    (OUT/"native_count_code.json").write_text(text)
    print(text,end="")


if __name__=="__main__":
    main()
