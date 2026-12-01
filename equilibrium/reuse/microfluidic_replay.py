"""Replay the printed Birtek et al. measurements, DOI 10.1126/sciadv.aea7598."""
import csv
from decimal import Decimal as D
from fractions import Fraction as F
from hashlib import sha256
from math import pi, tanh
from pathlib import Path
import re
from statistics import mean, median
from subprocess import check_output
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / '.cache' / 'maze-microfluidics'
PDF_SHA = 'cf2333f5e0be724f92fe4ee6fb570a9a4772b75c6adf1ca9a2c76131082231e3'
XML_SHA = '5b6edbd0b2cf4573701a44a8609715b989c4875e032a914f5aaf470728cde232'
NUMBER = r'\d+(?:\.\d+)?'
MARGINS = (5, 10, 20, 30)


def pinned(name, digest):
    path = CACHE / name
    assert sha256(path.read_bytes()).hexdigest() == digest, path
    return path


def section(text, start, stop):
    return text.split(start, 1)[1].split(stop, 1)[0]


def numeric_rows(table, n):
    return [tuple(map(D, row.split())) for row in table.splitlines()
            if re.fullmatch(rf'\s*{NUMBER}(?:\s+{NUMBER}){{{n-1}}}\s*', row)]


def write(name, rows):
    with (HERE / f'microfluidic-{name}.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def duct_factor(w, h):
    h, w = sorted((float(w), float(h)))
    # The omitted positive series tail is bounded by 1/(4*9999**4).
    series = sum(tanh(n*pi*w/(2*h))/n**5 for n in range(1, 10000, 2))
    return 1/(w*h**3*(1-192*h*series/(pi**5*w)))


def relative_range(prediction, measured):
    lo = prediction[0]/measured[1]
    hi = prediction[1]/measured[0]
    return max(lo-1, 1-hi, 0), max(hi-1, 1-lo)


def resistance(text):
    data = numeric_rows(section(text, 'SI Table 5. Details', 'SI.7.'), 8)
    assert [r[0] for r in data] == list(map(D, ('.5', '1', '2', '4', '8', '10', '20', '40')))
    half = D('.05')
    output = []
    for target, w, h, mw, mh, actual, ml, comsol in data:
        divisor = duct_factor(w, h)
        geometry = float(target)*duct_factor(mw, mh)/divisor
        # Domain monotonicity places the extrema at these dimension corners.
        geometry_min = float(target)*duct_factor(mw+half, mh+half)/divisor
        geometry_max = float(target)*duct_factor(mw-half, mh-half)/divisor
        for method, pred, lower, upper in (
            ('nominal', target, target, target),
            ('rectangular', geometry, geometry_min*(1-1e-12), geometry_max*(1+1e-12)),
            ('uFG', ml, ml-half, ml+half),
            ('COMSOL', comsol, comsol-half, comsol+half),
        ):
            relative = abs(float(pred)/float(actual)-1)
            low, high = relative_range((float(lower), float(upper)),
                                       (float(actual-half), float(actual+half)))
            output.append(dict(target=target, design_width=w, design_height=h, measured_width=mw,
                               measured_height=mh, measured_resistance=actual, method=method,
                               predicted_resistance=f'{pred:.9f}', prediction_lower=f'{lower:.9f}',
                               prediction_upper=f'{upper:.9f}', absolute_error=f'{abs(float(pred)-float(actual)):.9f}',
                               relative_error_pct=f'{100*relative:.8f}',
                               rounding_lower_pct=f'{100*low:.8f}', rounding_upper_pct=f'{100*high:.8f}'))
    write('fabrication', output)
    summary = []
    for method in ('nominal', 'rectangular', 'uFG', 'COMSOL'):
        subset = [row for row in output if row['method'] == method]
        error = [D(row['relative_error_pct']) for row in subset]
        lower = [D(row['rounding_lower_pct']) for row in subset]
        upper = [D(row['rounding_upper_pct']) for row in subset]
        for m in MARGINS:
            summary.append(dict(method=method, error_margin_pct=m,
                                point_passes=sum(v<=m for v in error),
                                passes_for_all_roundings=sum(v<=m for v in upper),
                                passes_possible=sum(v<=m for v in lower),
                                mean_abs=f'{mean(D(row["absolute_error"]) for row in subset):.8f}',
                                mean_relative_pct=f'{mean(error):.8f}', median_relative_pct=f'{median(error):.8f}',
                                mean_rounding_lower_pct=f'{mean(lower):.8f}',
                                mean_rounding_upper_pct=f'{mean(upper):.8f}'))
    write('fabrication-summary', summary)


def blank_replay(text):
    table1 = section(text, 'SI Table 1. Experimental resistance measurement results', 'SI Figure 4.')
    table2 = section(text, 'SI Table 2. Measured channel', 'SI.4.')
    pairs = {}
    for protocol, label in (('ramp50s', '50 s'), ('ramp100s', '100 s'), ('steady400mbar', '400')):
        rx = re.compile(rf'^\s*{label}\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})'
                        rf'\s+{label}\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*$', re.MULTILINE)
        triplets = [tuple(map(D, m)) for m in rx.findall(table1)]
        assert len(triplets) == 4, protocol
        pairs[protocol] = [group[j:j+3] for group in triplets for j in (0, 3)]
    declared = [D(v) for line in table1.splitlines()
                for v in re.findall(rf'Average\s+({NUMBER})', line)]
    summary = numeric_rows(table2, 5)
    assert len(declared) == len(summary) == 8
    assert [x[0] for x in summary] == list(range(1, 9))
    printed_unit = D('.01')
    rows = []
    for protocol, readings in pairs.items():
        for i, (combined, blank, author) in enumerate(readings):
            pooled = median(reading[1] for j, reading in enumerate(readings) if i != j)
            matched = combined-blank
            assert abs(matched-author)<=D('1.5')*printed_unit, (protocol, i)
            unmatched = combined-pooled
            rows.append(dict(design=i+1, protocol=protocol, measured_total=combined,
                             matched_system=blank, pooled_system=pooled, printed_chip_resistance=author,
                             matched_subtraction=matched, matched_lower=matched-printed_unit,
                             matched_upper=matched+printed_unit, pooled_subtraction=unmatched,
                             pooled_lower=unmatched-printed_unit, pooled_upper=unmatched+printed_unit,
                             pooled_minus_matched=unmatched-matched))
    write('blank', rows)
    discrepancies = []
    for i, printed in enumerate(declared):
        individual = [row for row in rows if row['design'] == i+1]
        rounded_mean = mean(row['printed_chip_resistance'] for row in individual)
        assert abs(printed-rounded_mean)<=printed_unit/2, i
        mismatch = summary[i][3] != printed
        discrepancies.append(dict(design=i+1, table1_recomputed_mean=f'{rounded_mean:.6f}',
                                  table1_printed_mean=printed, table2_printed_mean=summary[i][3],
                                  table_labels_disagree=int(mismatch),
                                  pooled_mean=f'{mean(row["pooled_subtraction"] for row in individual):.6f}'))
    write('blank-summary', discrepancies)
    nonpositive = sum(row['pooled_subtraction']<=0 for row in rows)
    abs_error = mean(abs(row['pooled_minus_matched']) for row in rows)
    print(f'Blank: {nonpositive}/24 pooled readings nonpositive; mean absolute shift {abs_error:.6f}.')


def flow_rows(text, xml):
    si7 = ' '.join(section(text, 'SI.7.', 'SI Figure 11.').split())
    body = [' '.join(''.join(p.itertext()).split()) for p in ET.parse(xml).findall('.//body//p')]
    main, = [p for p in body if 'The third design, with four outlets' in p]
    inputs = [
        # The publisher gives the SI.7 values across multiple sentences.
        ('SI.7', 2, ('3.9','1.0'), ('5.7','1.5'),
         ('~3.9 µL/min and ~1.0 µL/min', '~5.7 µL/min and ~1.5 µL/min')),
        ('SI.7', 3, ('6','4','2'), ('6.7','4.0','1.9'),
         ('~6, ~4, and ~2 µL/min', '~6.7 µL/min and ~4.0 µL/min', '~1.9 µL/min')),
        ('SI.7', 4, ('6','5','4','3'), ('6','3.9','4.9','3.0'),
         ('~6, ~5, ~4, and ~3 µL/min', '~6 µL/min', '~3.9 µL/min', '~4.9 µL/min', '~3.0 µL/min')),
        ('main', 2, ('3.95','1.02'), ('5.73','1.47'), ('3.95 and 1.02', '5.73 and 1.47')),
        ('main', 3, ('5.92','4.03','2.01'), ('6.65','3.91','1.95'), ('5.92, 4.03, and 2.01', '6.65, 3.91, and 1.95')),
        ('main', 4, ('6.10','3.99','5.08','3.03'), ('6.0','3.91','4.87','3.01'),
         ('6.10, 3.99, 5.08, and 3.03', '6.0, 3.91, 4.87, and 3.01')),
    ]
    assert '±0.3 µL/min' in si7
    rows = []
    for source, n, targets, measured, snippets in inputs:
        assert all(snippet in (si7 if source == 'SI.7' else main) for snippet in snippets), (source, n)
        targets, measured = list(map(F, targets)), list(map(F, measured))
        point = [q/g for g,q in zip(targets, measured, strict=True)]
        lo = [(q-F(3,10))/g for g,q in zip(targets, measured, strict=True)]
        hi = [(q+F(3,10))/g for g,q in zip(targets, measured, strict=True)]
        # The extrema may be chosen on distinct outlets. The minimum is zero if all ratios can coincide.
        e = lambda high, low: max(0, (high-low)/(high+low))
        best = e(max(lo), min(hi))
        worst = max(e(hi[i], lo[j]) for i in range(n) for j in range(n) if i != j)
        optimal = e(max(point), min(point))
        assert best <= optimal <= worst
        rows.append(dict(source=source, outlets=n, target=' '.join(str(float(g)) for g in targets),
                         measured=' '.join(str(float(q)) for q in measured),
                         common_multiplier=f'{2/float(max(point)+min(point)):.9f}',
                         original_max_relative_pct=f'{100*max(abs(float(r)-1) for r in point):.8f}',
                         best_scaled_max_relative_pct=f'{100*float(optimal):.8f}',
                         fluctuation_lower_pct=f'{100*float(best):.8f}',
                         fluctuation_upper_pct=f'{100*float(worst):.8f}'))
    write('outlets', rows)


if __name__ == '__main__':
    pdf = pinned('supplement.pdf', PDF_SHA)
    main_xml = pinned('oai.xml', XML_SHA)
    text = check_output(['pdftotext', '-layout', pdf, '-'], encoding='utf-8')
    resistance(text)
    blank_replay(text)
    flow_rows(text, main_xml)
