"""Replay the archived nested-grid pressure bounds without fitting any policies."""
import csv

import numpy as np

from compromise_verify import UNIT
from pair_transfer import N
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from regional_mesh import materials, refined
from regional_price import Price
from regional_summary import check_rule
from regional_verify import responding


def check_cuts(row, loc, raw, proof, pools):
    levels = {name: Price(row, loc, proof['cuts'], values).score('affine', pools)
              for name, values in raw.items()}
    assert levels == proof['lower']
    return min(levels.values())


def main():
    archive = read('regional-mesh.json.gz')
    followup = read('regional-mesh-local.json.gz')
    local = {r['grid']: r for r in followup['rows']}
    assert sorted(local) == [64, 128] and len(followup['rows']) == 2
    records = {(r['site'], r['grid'], r['read']): r for r in archive['rows']}
    assert len(archive['rows']) == len(records) == 8
    table = []
    for site, material in materials():
        base, _, original_pressure = refined(material, 1)
        for factor in (2, 4):
            row, raw, pressure = refined(material, factor)
            change = sum(abs(a-b) for key in ('mass', 'background')
                         for a, b in zip(base[key], row[key], strict=True))
            for rid, group in ((59, 8), (61, 21)):
                r = records[site, N*factor, rid]
                assert r['group'] == group and r['change_l1_units'] == change
                for assembly in pressure:
                    np.testing.assert_allclose(
                        [r['pressure'][assembly], r['original_pressure'][assembly]],
                        [pressure[assembly], original_pressure[assembly]], atol=0, rtol=1e-10)
                loc = MENU[rid]
                pools = {j: c for j, c in enumerate(condition(row, loc, 0)['columns'])
                         if j != group and len(c) > 1}
                common = r['common']
                assert check_cuts(row, loc, raw, common['full'], {}) > LIMIT
                lower = check_cuts(row, loc, raw, common, pools)
                upper = check_rule(row, loc, common['rule'], raw)
                _, bent = responding(row, loc, common['rule'])
                assert upper <= LIMIT < lower and group in bent
                original_regions = " ".join(map(str, bent))
                extra_lp = 0
                if site == 'Descalvado' and rid == 61:
                    extra = local[N*factor]
                    assert extra['status'] == 'single region sufficient'
                    upper = check_rule(row, loc, extra['rule'], raw)
                    _, bent = responding(row, loc, extra['rule'])
                    assert upper <= LIMIT and bent == [group]
                    extra_lp = extra['lp']
                item = dict(site=site, grid=N*factor, column=29 if rid == 59 else 31,
                            group=group, nonlinear_regions=" ".join(map(str, bent)),
                            original_regions=original_regions, joint_lower=lower, joint_upper=upper,
                            nominal=pressure['head'], original_nominal=original_pressure['head'],
                            release_l1_units=change, lp=r['lp'], followup_lp=extra_lp)
                for k, arm in enumerate(r['singles'], 1):
                    if k == 1 and rid == 59:
                        assert arm['status'] == 'global affine'
                        cap = check_rule(row, loc, arm['rule'], raw, (k,))
                        assert cap <= LIMIT and not responding(row, loc, arm['rule'])[1]
                        item['maximum_affine_upper'] = cap
                    else:
                        assert arm['status'] == 'named bend' and all(c['k'] == k for c in arm['cuts'])
                        level = check_cuts(row, loc, raw, arm, pools)
                        assert level > LIMIT
                        item['maximum_lower' if k == 1 else 'top_two_lower'] = level
                table.append(item)
    with (HERE/'regional-mesh.csv').open('w') as f:
        columns = list(dict.fromkeys(key for r in table for key in r))
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    for grid in (64, 128):
        subset = [r for r in table if r['grid'] == grid]
        lo = max(max(r['joint_upper'], r.get('maximum_affine_upper', 0)) for r in subset)
        hi = min(min(r['top_two_lower'], r.get('maximum_lower', UNIT)) for r in subset)
        matched = sum(r['nonlinear_regions'] == str(r['group']) for r in subset)
        print(f'{grid} x {grid}: named necessity and common feasibility '
              f'[{100*lo/UNIT:.10f}%, {100*hi/UNIT:.10f}%), '
              f'{matched}/{len(subset)} witnessed by a single nonlinear region')
    print('LPs', sum(r['lp']+r['followup_lp'] for r in table),
          'search CPU seconds', archive['cpu']+followup['cpu'])


if __name__ == '__main__':
    main()
