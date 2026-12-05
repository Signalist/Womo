"""Check whole-panel scores and the certificate cost even as the requested share tends to zero."""
import argparse
from itertools import combinations, product
import json

import numpy as np

from decision_share import (RESULTS, RULES, SHARE, certificate, share_terms, simulation, weather)


def separation(m):
    a = .1/(m-1)
    f = np.tile([0, -a, a], (m, 1))
    f[0] = [0, 2, 2]
    y = np.full(m, a/(4*(m-1)))
    y[0] = 2
    actual = abs(f-y[:, None]).sum(0)
    assert actual.argmin() == 2 and actual[2] < actual[1]
    assert certificate(abs(f[0]-y[0]), f[1:], 0, "share") >= 1
    assert certificate(np.zeros(3), f, 0, "share") == -1
    for k in range(m):
        alternate = y.copy()
        alternate[k] = 0 if k == 0 else -a
        assert abs(f-alternate[:, None]).sum(0).argmin() != 2
    return dict(coordinates=m, exact_required=m, positive_ninety_percent_required=1,
                lower_guaranteed_gain_ratio=(2-.1)/(2+.1))


def benefit_floor(known_gain, f, p):
    """A positive uniform share exists iff each zero-gain worst face for this action has zero oracle gain."""
    rows = np.arange(len(p))
    offset = f - f[rows, :, p][:, :, None]
    distance = abs(offset)
    lower = known_gain-distance.sum(axis=1)
    # On the argmin face for action j, k can earn +|k-p| only on the opposite side of p.
    opposite = np.sign(offset[:, :, :, None])*np.sign(offset[:, :, None, :]) <= 0
    maximum_on_face = known_gain[:, None, :] + (np.where(opposite, 1, -1)*distance[:, :, None, :]).sum(axis=1)
    return (lower > 0) | ((lower == 0) & (maximum_on_face.max(axis=2) <= 0))


def finite_checks():
    rng = np.random.default_rng(887420)
    binary, three = 0, 0
    for count in (2, 3):
        for _ in range(240):
            f = rng.integers(-3, 4, size=(3, count))
            known = rng.integers(0, 5, size=count)
            p = int(rng.integers(count))
            # Include the vertices of every affine cell, and test points outside both extremes.
            grids = [np.unique(np.r_[coord, coord.min()-2, coord.max()+2]) for coord in f]
            z = np.array(list(product(*grids)))
            losses = known + abs(z[:, :, None]-f).sum(axis=1)
            g = losses[:, p, None] - losses
            gain = known[p]-known
            optimal = g.max(axis=1)
            for num in (1, 5, 9, 10):
                brute = (10*g >= num*optimal[:, None]).all(axis=0)
                rho = num/10
                lower = gain[:, None]-rho*gain[None, :]+share_terms(f,p,rho).sum(axis=0)
                np.testing.assert_array_equal(brute, (lower >= -1e-12).all(axis=1))
                if count == 2:
                    np.testing.assert_array_equal(brute, (g == optimal[:, None]).all(axis=0))
            positive = ((g >= 0) & ((optimal[:, None] == 0) | (g > 0))).all(axis=0)
            np.testing.assert_array_equal(positive, benefit_floor(gain[None],f[None],np.array([p]))[0])
            if count == 2:
                binary += 1
            else:
                three += 1
    return dict(binary_panels=binary,three_candidate_panels=three,
                budgets=[separation(m) for m in (2,8,32,128)])


def review(name, data):
    error, f, y, future, units, _ = data
    saved = np.genfromtxt(RESULTS/f"decision_share_{name}.csv", delimiter=",", names=True)
    report = json.loads((RESULTS/f"decision_share_{name}.json").read_text())
    n,m,_ = f.shape
    scale = error.shape[1]+m
    visible = error.reshape(n,4,-1,3).sum(axis=2)
    initial = visible.sum(axis=1)
    p = initial.argmin(1)
    rows = np.arange(n)
    omit = (initial[:, None]-visible).argmin(2)
    margin = np.take_along_axis(visible,omit[:, :, None],axis=2)[:,:,0]-visible[rows,:,p]
    ranks = np.argsort(-np.maximum(margin,0).sum(1)/scale,kind="stable")
    required = ranks[:report["primary_ranks"]]
    np.testing.assert_array_equal(p,saved["provisional"])
    complete = initial + abs(f-y[:,:,None]).sum(axis=1)
    gain = (complete[rows,p,None]-complete)/scale
    for j in range(3):
        np.testing.assert_allclose(gain[:,j],saved[f"gain_{j}"],rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(future[:,j],saved[f"future_mse_{j}"],atol=1e-13)
    floors = np.full((n,3),m,int)
    # For every first-B window, price every possible coordinate subset. Independently
    # compute the least share margin by evaluating the loss itself at all forecast knots.
    indices = required
    for start in range(0,len(indices),128):
        batch = indices[start:start+128]
        rr = np.arange(len(batch))
        pp = p[batch]
        ff = f[batch].astype(np.longdouble)
        yy = y[batch].astype(np.longdouble)
        initial_gain = initial[batch,pp,None].astype(np.longdouble)-initial[batch].astype(np.longdouble)
        loss = abs(yy[:,:,None]-ff)
        observed_gain = loss[rr,:,pp][:,:,None]-loss
        for size in range(m):
            for subset in combinations(range(m),size):
                seen = np.zeros(m,bool)
                seen[list(subset)] = True
                g = initial_gain + observed_gain[:,seen].sum(1)
                unseen = ff[:,~seen]
                any_positive = benefit_floor(g,unseen,pp).any(axis=1)
                floors[batch[any_positive],0] = np.minimum(floors[batch[any_positive],0],size)
                for col, fraction in ((1,9),(2,10)):
                    baseline = 10*g[:,:,None] - fraction*g[:,None,:]
                    worst = np.full((len(batch),m-size,3,3),np.inf,dtype=np.longdouble)
                    for knot in range(3):
                        absolute = abs(unseen-unseen[:,:,knot,None])
                        benefit = absolute[rr,:,pp][:,:,None]-absolute
                        worst = np.minimum(worst,10*benefit[:,:,:,None]-fraction*benefit[:,:,None,:])
                    admitted = ((baseline+worst.sum(axis=1)).min(axis=2)>=0).any(axis=1)
                    floors[batch[admitted],col] = np.minimum(floors[batch[admitted],col],size)
    for col, field in ((1,"price_share"),(2,"price_exact")):
        np.testing.assert_array_equal(floors[indices,col],saved[field][indices])
    assert np.all(floors[indices,0] <= floors[indices,1])
    eligible = gain.max(axis=1)
    for rule in RULES:
        action = saved[f"{rule}_action"].astype(int)
        resolved = saved[f"{rule}_resolved"].astype(bool)
        assert saved[f"{rule}_depth"].sum() == report[rule]["spent"] == report["scalar_budget"]
        np.testing.assert_allclose(gain[rows,action].sum(),report[rule]["current_gain"],atol=1e-11)
        np.testing.assert_allclose(future[rows,action].mean(),report[rule]["future_mse"],atol=1e-12)
        share = SHARE if rule in ("share","separate") else 1.
        assert np.all(gain[rows,action][resolved] >= share*eligible[resolved]-1e-11)
    price = floors[indices].mean(axis=0)
    return dict(windows=n, first_b=len(indices), masks_per_rank=2**m, minimum_price_positive=price[0],
                minimum_price_ninety=price[1],minimum_price_exact=price[2],
                positive_price_reduction=1-price[0]/price[2],
                any_positive_can_save_windows=int(np.sum(floors[indices,0] < floors[indices,2])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("theory","weather","burgers","reaction"))
    mode = parser.parse_args().mode
    if mode == "theory":
        result = finite_checks()
    else:
        idx = ("weather","burgers","reaction").index(mode)
        data = weather("decision_share_weather.json") if mode=="weather" else simulation(mode,idx-1)
        result = review(mode,data)
    (RESULTS/f"decision_share_{mode}_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(mode,result,flush=True)


if __name__=="__main__":
    main()
