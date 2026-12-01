"""Recover the five flow-matched spacing controls from the publisher's Table 5."""
import csv
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
SOURCE = ('https://mdpi-res.com/d_attachment/agriculture/agriculture-15-01681/'
          'article_deploy/agriculture-15-01681-v2.pdf')
DIGEST = '9912bd0d4abb90c175a1141ec5d1045429549f63a7e5d3f552d2ef72c6aeadeb'
FLOW_SETTINGS = ('0.0009', '0.0018', '0.0027', '0.0036', '0.0045')
RELATIVE_DISPLAY_ERROR = Decimal('0.05')


def matched_rows():
    path = HERE.parents[1]/'.cache'/'pressure-data'/'pneumatic-manifold-1681.pdf'
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE, timeout=60) as response:
            data = response.read()
        assert sha256(data).hexdigest() == DIGEST
        path.write_bytes(data)
    assert sha256(path.read_bytes()).hexdigest() == DIGEST
    text = check_output(['pdftotext', '-layout', str(path), '-'], text=True)
    table = text.split('Table 5. Results and each π equation.',1)[1]
    rows = [line.split() for line in table.splitlines() if line.split() and line.split()[0] in FLOW_SETTINGS]
    assert tuple(row[0] for row in rows) == FLOW_SETTINGS
    for flow, pi25, p25, _, _, _, pi30, p30, _, _, _ in rows:
        assert pi25 == pi30
        yield flow, Decimal(p25), Decimal(p30)


def main():
    replay = []
    errors = []
    for flow, p25, p30 in matched_rows():
        delta = p30-p25
        transfer = 100*abs(delta)/p30
        errors.append(transfer)
        lo, hi = sorted((p25,p30))
        cap_lo = lo*(1+RELATIVE_DISPLAY_ERROR)
        cap_hi = hi*(1-RELATIVE_DISPLAY_ERROR)
        cap = (cap_lo,cap_hi) if cap_lo < cap_hi else ('','')
        replay.append([flow,p25,p30,delta,f'{transfer:.6f}',*cap])
    assert [row[0] for row in replay if row[-2] != ''] == ['0.0018','0.0036']
    with (HERE/'pneumatic-manifold-control.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('branch1_flow_m3_per_s','p_spacing25_pa','p_spacing30_pa','shift_pa',
                         'spacing_blind_transfer_error_pct','separating_cap_low','separating_cap_high_open'))
        writer.writerows(replay)
    print(f'{len(replay)} paired settings. Spacing-blind transfer mean absolute relative error {sum(errors)/len(errors):.4f}%.')
    print('Two pairs retain a separating pressure cap under the relative-display error sensitivity.')


if __name__=='__main__':
    main()
