"""Reprice original MADE transfer witnesses and replay continuous rules."""
from collections import Counter

from pair_transfer import Independent, N, Plenum
from pressure_gap import read
from read_one import LIMIT, MENU
from regional_joint_check import verify
from regional_made import DIGEST, MAPS, READS, tiles
from regional_rocks import fields
from regional_summary import check_rule
from regional_verify import lower, responding


def affine_certificate(row, loc, raw, record):
    status = record['status']
    tails = tuple(record['tails'])
    if status == 'pass':
        rule = record['rule']
        assert check_rule(row, loc, rule, raw, tails) <= LIMIT
        assert not responding(row, loc, rule)[1]
    elif status == 'fail':
        groups = range(len(row['mass']))
        for name, field in raw.items():
            value = lower(row, loc, record['cuts'], field, groups, 'affine')
            assert value == record['lower'][name] > LIMIT
    return status


def check_read(row, raw, record):
    loc, group = MENU[record['read']], record['group']
    common = affine_certificate(row, loc, raw, record['common'])
    if common == 'pass':
        assert record['status'] == 'shared affine passes'
        return common, False

    exclusion = record['exclusion']
    item = dict(exclusion['proof'], mode='all', group=group, bounds=exclusion['bounds'])
    verify(row, loc, item, exclusion['witnesses'], raw)
    necessary = min(pair[0] for pair in item['bounds'].values()) > LIMIT
    split = [affine_certificate(row, loc, raw, part) for part in record['separate']]
    construction = record['construction']
    rule = construction if record['read'] == 59 else construction.get('rule')
    sufficient = False
    if rule:
        assert check_rule(row, loc, rule, raw) <= LIMIT
        bent = responding(row, loc, rule)[1]
        assert not necessary or group in bent
        sufficient = set(bent) <= {group}
    expected = {(True, True): 'region alone necessary and sufficient', (True, False): 'region necessary',
                (False, True): 'region alone sufficient', (False, False): 'unresolved'}
    assert record['status'] == expected[necessary, sufficient]
    return record['status'], common == 'fail' and split == ['pass', 'pass']


def main():
    archive = read('regional-made.json.gz')
    assert archive['complete'] and archive['source_sha256'] == DIGEST
    assert len(archive['rows']) == 32 and archive['solves'] == 64
    assert archive['lp'] <= 24000 and archive['cpu'] <= 900
    engines = {'head': Independent(N), 'flow': Plenum()}
    counts = {name: Counter() for name in MAPS}
    for (name, y, x, digest, material), record in zip(tiles(), archive['rows'], strict=True):
        assert (name, y, x, digest) == (record['model'], record['y'], record['x'], record['sha256'])
        assert tuple((d['read'], d['group']) for d in record['reads']) == READS
        row, raw = fields(engines, material)
        statuses = []
        for entry in record['reads']:
            status, disclosure = check_read(row, raw, entry)
            counts[name][entry['read'], status] += 1
            counts[name]['disclosure crossings'] += int(disclosure)
            statuses.append(status)
        switch = statuses == ['region alone necessary and sufficient'] * 2
        counts[name]['switch windows'] += int(switch)
        if switch:
            print(name, y, x, 'both sides of switch independently replayed')
    for name, counter in counts.items():
        print(name, dict(counter))
    print('Verified all 64 read records.', archive['lp'], 'LPs in the producing run.')


if __name__ == '__main__':
    main()
