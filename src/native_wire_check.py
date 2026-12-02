"""Verify the arbitrary-message variance bound and native status framing."""

from fractions import Fraction
from itertools import combinations
import json

import numpy as np

from native_air import FIT as FORECAST, PILOT, TEST, get_archive, limited, sha, station_bytes
from native_availability import FIT as PREVALENCE, OUT, prefix_windows
from native_count_code import decode_count
from native_exchange_weather import model_pair
from native_menu import probabilities
from native_menu_weather import BASIS, MASKS
from native_wire import COMPLETE_RESIDUE, FORMATS, decode, encode, field


def gap(first,last):
    return Fraction(last-first,last+first)


def contiguous_collisions(size):
    """Smallest maximal count separation over partitions into consecutive blocks."""
    rows={}
    for labels in range(1,size+1):
        path=[Fraction(0)]*(size+1)
        cuts=[[] for _ in range(size+1)]
        for last in range(1,size+1):
            if labels==1:
                path[last]=gap(1,last)
            else:
                candidates=[(max(rows[labels-1][0][j],gap(j+1,last)),j)
                            for j in range(labels-1,last)]
                if candidates:
                    path[last],cut=min(candidates)
                    cuts[last]=rows[labels-1][1][cut]+[cut]
        rows[labels]=(path,cuts)
    brute={}
    for labels in range(1,size+1):
        brute[labels]=min(max(gap(lo+1,hi) for lo,hi in zip((0,*split),(*split,size)))
                          for split in combinations(range(1,size),labels-1))
        assert rows[labels][0][size]==brute[labels]
    return [{"labels":key,"separation":str(value),"relative_variance_lower":str(1+Fraction(3,4)*value**2),
             "partition_cuts":rows[key][1][size]} for key,value in brute.items()]


def sharp_example():
    p=Fraction(2,3)
    q=Fraction(1,3)
    common=2/(p*(1+2))
    ratios=[]
    for count in (1,2):
        separate=(Fraction(1,count)-q*common)/(p-q)
        vals=(common,separate,0)
        assert sum(vals)*q==Fraction(1,count)
        risk=q*sum((v-Fraction(1,count))**2 for v in vals)
        base=(1/p-1)/count**2
        ratios.append(risk/base)
    assert ratios==[Fraction(4,3)]*2
    return {"ambiguous_counts":[1,2],"same_mask_probability":"1/3","coordinate_inclusion":"2/3",
            "sharp_relative_variance":str(ratios[0])}


def check_code():
    for scheme in FORMATS:
        for size in range(20):
            values=np.arange(size,dtype=int)%19
            zipped,bits=encode(values,scheme)
            expected=values if scheme=="full" else values%13
            np.testing.assert_array_equal(decode(zipped,scheme),expected)
            assert len(zipped)==4+(bits+7)//8
            if size:
                try:
                    decode(zipped[:-1],scheme)
                except ValueError:
                    pass
                else:
                    raise AssertionError("A truncated frame was accepted.")
    labels=[field(residue,"prefix")[1] for residue in range(13)]
    assert sum(2**(4-ell) for ell in labels)==16 and labels.count(2)==1 and labels.count(4)==12


def score_records(raw,old,prevalence):
    rec,_,flags,_,_=prefix_windows(raw,2,old)
    f=model_pair(rec,old["reduced"],old["full"],limited)[:,:18]
    a=f[:,:,2]+old["full"]["moments"]["center"][:18]
    cov=np.array(old["full"]["moments"]["covariance"])[:18,:18]
    inclusion=probabilities(-f@BASIS/9,cov)@np.array(
        [[j in mask for j in range(18)] for mask in MASKS])
    actual=(np.where(flags,rec.future[:,:18],a)[:,:,None]-f)**2 @ BASIS
    center=((a[:,:,None]-f)**2@BASIS)*np.asarray(prevalence["rates"])[:,None]
    numerator=center.sum(axis=1)[:,None] + ((flags[:,:,None]*actual-center)[:,MASKS] /
                                             inclusion[:,MASKS,None]).sum(axis=2)
    return flags,numerator


def measure_stream(flags,numerator):
    count=flags.sum(axis=1)
    local=flags[:,MASKS]
    present=count>0
    target=numerator[present]/count[present,None,None]
    outputs={}
    for scheme in FORMATS:
        packed,bits=encode(count,scheme)
        assert len(packed)==4+(bits+7)//8
        label=decode(packed,scheme)
        decoded=np.broadcast_to(label[:,None],local.shape[:2]) if scheme=="full" else decode_count(label[:,None],local)
        np.testing.assert_array_equal(decoded,np.broadcast_to(count[:,None],decoded.shape))
        np.testing.assert_array_equal(numerator[present]/decoded[present,:,None],target)
        outputs[scheme]={"payload_bits":bits,"framed_bytes":len(packed),"sha256":sha(packed)}
    return outputs


def test_archive():
    old,prevalence=json.loads(FORECAST.read_text()),json.loads(PREVALENCE.read_text())
    archive=get_archive()
    assert sha(archive)==old["archive_sha256"]==prevalence["archive_sha256"]
    raw=station_bytes(archive)
    values=[]
    sites=[]
    for site in TEST:
        assert sha(raw[site])==old["member_sha256"][site]
        flags,numerator=score_records(raw[site],old,prevalence)
        values.append((flags,numerator))
        sites.append({"site":site,"windows":len(flags),"formats":measure_stream(flags,numerator)})
    all_flags,all_values=map(np.concatenate,zip(*values))
    counts=all_flags.sum(axis=1)
    encoded=measure_stream(all_flags,all_values)
    separate={name:sum(site["formats"][name]["framed_bytes"] for site in sites) for name in FORMATS}
    pilot_counts=[]
    for site in PILOT:
        _,_,flags,_,_=prefix_windows(raw[site],1,old)
        pilot_counts.extend((flags.sum(axis=1)%13).tolist())
    histogram=np.bincount(pilot_counts,minlength=13)
    ranking=sorted(histogram,reverse=True)
    assert histogram[COMPLETE_RESIDUE]==ranking[0] and ranking[0]>=ranking[1]+ranking[2]
    return {"prefix_eligible_windows":len(counts), "zero_counts":int((counts==0).sum()),
            "complete":int((counts==18).sum()),"replayed_masks":9*len(counts),
            "max_score_delta":0,"streams":encoded,"separate_station_total_bytes":separate,
            "pilot_residue_histogram":histogram.tolist(),"sites":sites}


if __name__=="__main__":
    check_code()
    out={"synthetic_sharp":sharp_example(),"native_uniform_label_penalties":contiguous_collisions(13),
         "raw":test_archive()}
    text=json.dumps(out,indent=2,allow_nan=False)+"\n"
    (OUT/"native_wire.json").write_text(text)
    print(text,end="")
