"""Certify the best three-label uniform-sampling code in a variance comparison."""

from fractions import Fraction
from itertools import combinations
from math import comb, prod
import json

from native_availability import OUT
from native_count_code_check import choose, unrestricted_table


N=18
B=6
FIT=((1,6,12,13,14,15),(5,7,8,9,10,11),(2,3,4,16,17,18))


def integer_reciprocals(counts):
    # At the interpolation nodes, (1 - product(1 - N/s))/N equals 1/N.
    common=prod(counts)
    samples=[(common-prod(s-j for s in counts))//j for j in range(1,B+1)]
    forward=[]
    for j in range(B):
        forward.append(samples[0]*(10*comb(N-1,j)//comb(B-1,j)))
        samples=[y-x for x,y in zip(samples,samples[1:])]
    return [sum(coef*choose(k,j) for j,coef in enumerate(forward)) for k in range(B)],10*common


def laws(count):
    one=[choose(count-1,k)*choose(N-count,B-1-k) for k in range(B)]
    two=[choose(count-2,k-1)*choose(N-count,B-1-k) for k in range(B)]
    return one,two


def ratios(count,square,divisor,one,two):
    mu2=Fraction(1,count**2)
    diagonal=Fraction(N*sum(p*w for p,w in zip(one,square)), B*comb(N-1,B-1)*divisor)-mu2
    off=Fraction(N*(B-1)*sum(p*w for p,w in zip(two,square)), B*(N-1)*comb(N-2,B-2)*divisor)-mu2
    constant=diagonal+(count-1)*off
    orthogonal=diagonal-off
    values=[]
    if count<N:
        ref=Fraction((N-B)*(N-count),B*(N-1)*count**2)
        values.append(constant/ref)
    else:
        assert constant==0
    if count>1:
        ref=Fraction((N-B)*N,B*(N-1)*count**2)
        values.append(orthogonal/ref)
    return max(values)


def worst(counts, table, stop=None):
    weights,divisor=integer_reciprocals(counts)
    squares=[x*x for x in weights]
    current=Fraction(0)
    for count in counts:
        current=max(current,ratios(count,squares,divisor**2,*table[count]))
        if stop is not None and current>=stop:
            break
    return current


def main():
    table={count:laws(count) for count in range(1,N+1)}
    upper=max(worst(block,table) for block in FIT)
    # Verify the fast integer coordinates against independent Newton interpolation
    # on all selected and all contiguous classes.
    contiguous=tuple(tuple(range(lo,lo+B)) for lo in range(1,N+1,B))
    for block in (*FIT,*contiguous):
        numerator,den=integer_reciprocals(block)
        assert [Fraction(v,den) for v in numerator]==unrestricted_table(N,B,block)
    candidate_masks=set()
    count=0
    for block in combinations(range(1,N+1),B):
        count+=1
        if worst(block,table,stop=upper)<upper:
            candidate_masks.add(sum(1<<(i-1) for i in block))
    all_bits=(1<<N)-1
    for m in candidate_masks:
        if not (m&1):
            continue
        for n in candidate_masks:
            if m&n==0:
                assert (all_bits^(m|n)) not in candidate_masks
    value={"scheduled":N,"sampled":B,"labels":3,"count_classes_examined":count,
           "classes_strictly_below_optimum":len(candidate_masks),
           "selected_classes":FIT,"exact_worst_relative_variance":str(upper),
           "worst_relative_variance":float(upper),
           "contiguous_worst_relative_variance":float(max(worst(block,table) for block in contiguous))}
    text=json.dumps(value,indent=2,allow_nan=False)+"\n"
    (OUT/"native_count_variance.json").write_text(text)
    print(text,end="")


if __name__=="__main__":
    main()
