"""Extract and replay thesis Figures 53 and 56 without treating plot marks as raw traces."""
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from subprocess import check_call
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / '.cache' / 'clogging-data'
PDF_SHA = '0ba7fcc7680b4cc9f7571ec9f1a0012ba07bd7adc9d3eea245f8b8cb4985a362'
LAYOUTS = ('bare', 'upstream_PRV', 'downstream_PRV')
COLORS = ('red', 'yellow', 'blue')
SOURCE = ('https://tdr.lib.ntu.edu.tw/retrieve/'
          '6db49715-03bb-4474-99a6-872b952fad48/ntu-113-2.pdf')


def get_pdf():
    CACHE.mkdir(parents=True,exist_ok=True)
    pdf = CACHE/'parallel-thesis.pdf'
    if pdf.exists():
        assert sha256(pdf.read_bytes()).hexdigest()==PDF_SHA, pdf
        return pdf
    with urlopen(Request(SOURCE,headers={'User-Agent':'Mozilla/5.0'}),timeout=30) as response:
        wrapped = response.read(10_000_001)
    first = wrapped.index(b'%PDF-')
    last = wrapped.rindex(b'%%EOF')+len(b'%%EOF')
    payload = wrapped[first:last]+b'\n'
    assert sha256(payload).hexdigest()==PDF_SHA
    pdf.write_bytes(payload)
    return pdf


@dataclass(frozen=True)
class Point:
    value: float
    radius: float

    @property
    def low(self):
        return self.value-self.radius

    @property
    def high(self):
        return self.value+self.radius


def get_panel(path, limits, peak, steps, is_pressure=False):
    xleft,xright,ytop,ybottom = limits
    data = np.array(Image.open(path).convert('RGB'))
    red,green,blue = data.transpose(2,0,1)
    masks = ((red>200)&(green<60)&(blue<60),
             (red>220)&(green>120)&(green<215)&(blue<55),
             (red<50)&(green<50)&(blue>65)&(blue<200))
    mult = peak/(ybottom-ytop)
    found = {}
    for ink, mask in zip(COLORS,masks,strict=True):
        ids, count = label(mask)
        assert count>0
        sizes = np.bincount(ids.ravel())
        for i, region in enumerate(find_objects(ids),1):
            if sizes[i]<6:
                continue
            y,x = region
            px = (x.start+x.stop-1)/2
            py = (y.start+y.stop-1)/2
            angle = 5*round(16*(px-xleft)/(xright-xleft))
            target_x = xleft+(xright-xleft)*angle/80
            if angle not in steps or abs(px-target_x)>3 or not ytop<=py<=ybottom:
                continue
            if not is_pressure and py>ybottom-1.4/mult:
                continue  # the flow markers are above the legend
            span = y.stop-y.start
            # Allow for raster centers, triangle anchor, and partial occlusion.
            radius = 3 if ink=='blue' or span>=13 else (17-span)/2+1
            key = angle,ink
            assert key not in found, key
            found[key] = Point((ybottom-py)*mult,radius*mult)
    return found


def save(name, rows):
    with (HERE/f'valve-parallel-{name}.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def points(pdf):
    with TemporaryDirectory(prefix='valve-',dir=CACHE) as path:
        scratch = Path(path)
        for first,last,prefix in ((89,90,'flow'),(97,97,'drop')):
            check_call(['pdfimages','-png','-f',str(first),'-l',str(last),pdf,scratch/prefix])
        figs = [('flow-002.png',(147.5,1182,50.5,794.5),75),
                ('flow-003.png',(140.5,1175,53.5,797.5),70),
                ('flow-006.png',(153.5,1188,55.5,799.5),70)]
        drop = get_panel(scratch/'drop-002.png',(171.5,1206,43.5,787.5),700,range(0,76,5),True)
        result = {}
        for site,color,(fig,limits,top_angle) in zip(LAYOUTS,COLORS,figs,strict=True):
            angles = range(0,top_angle+1,5)
            flow = get_panel(scratch/fig,limits,5,angles)
            assert len([k for k in flow if k[1]=='blue'])==len(angles)
            result[site] = {a:(flow.get((a,'red')),flow[a,'yellow'],flow[a,'blue'],drop[a,color])
                            for a in angles}
        return result


def ratio_limits(x, x0):
    return (x.value/x0.value,x.low/x0.high,x.high/x0.low)


def miss(observed, interval):
    return observed.high<interval[0] or observed.low>interval[1]


def number(x):
    return '' if x is None else f'{x:.6f}'


def figure(data):
    fig, axes = plt.subplots(1,3,figsize=(7.1,2.2),sharey=True,layout='constrained')
    for ax,title,group in zip(axes,('Without regulator','Upstream regulator','Downstream regulator'),
                              data.values(),strict=True):
        _,q20,_,p0 = group[0]
        angles = list(group)
        ratios = [ratio_limits(group[a][-1],p0) if a else (1,1,1) for a in angles]
        mean_p, low, high = np.asarray(ratios).T
        q2 = np.array([group[a][1].value/q20.value for a in angles])
        ax.errorbar(angles,mean_p,yerr=[mean_p-low,high-mean_p],fmt='o',color='#212121',
                    markersize=2.8,elinewidth=.9,label='Digitized pressure')
        ax.plot(angles,q2,color='#0369a1',linewidth=1.35,label='Linear proxy')
        ax.plot(angles,q2**2,color='#bf4a13',linewidth=1.35,linestyle='--',label='Quadratic proxy')
        ax.set(title=title,xticks=(0,25,50,75),ylim=(.9,1.75),xlabel='Closure angle (°)')
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Pressure / open pressure')
    axes[0].legend(loc='upper left',fontsize=7,frameon=False)
    fig.savefig(HERE/'valve-parallel-proxies.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def diagnostic(data):
    rows = []
    decisions = []
    p_ref = data['bare'][0][-1]
    for site, group in data.items():
        _,q20,total0,p0 = group[0]
        for angle,(q1,q2,total,p) in group.items():
            q_point, q_low, q_high = ratio_limits(q2,q20) if angle else (1,1,1)
            total_point, total_low, total_high = ratio_limits(total,total0) if angle else (1,1,1)
            inferred = Point(total.value-q2.value,total.radius+q2.radius)
            balance = abs(q1.value-q2.value)/total.value if q1 else None
            predictions = {}
            for n in (1,2):
                model = p0.value*q_point**n
                proxy = (p0.low*q_low**n,p0.high*q_high**n)
                with_series = (p0.low*min(q_low,total_low)**n,p0.high*max(q_high,total_high)**n)
                predictions.update({f'pressure_proxy_n{n}_kpa':number(model),
                                    f'proxy_n{n}_signed_error_pct':number(100*(model-p.value)/p.value),
                                    f'proxy_n{n}_outside_digitization':int(miss(p,proxy)),
                                    f'series_n{n}_outside_digitization':int(miss(p,with_series))})
            record = dict(layout=site, angle_deg=angle)
            for variable,result in (('q1',q1),('q2',q2),('q_total',total),('drop_kpa',p)):
                record[variable] = number(result.value if result else None)
                record[variable+'_digitization_radius'] = number(result.radius if result else None)
            record.update(q1_visible=int(q1 is not None), q1_from_conservation=number(inferred.value),
                          conservation_residual=None if q1 is None else number(total.value-q1.value-q2.value),
                          point_imbalance_pct=number(None if balance is None else 100*balance),
                          q2_share_pct=number(100*q2.value/total.value), total_over_open=number(total_point),
                          pressure_over_open=number(p.value/p0.value), measured_power_w=number(p.value*total.value/60))
            rows.append(dict(**record,**predictions))
            for pressure_cap in (1.5,2):
                for imbalance_cap in (.10,.20):
                    for q0,band in ((Point(2,0),'2_lpm'),(total0,'within_layout_open')):
                        flow = (1,1) if q0 is total else (total.low/q0.high,total.high/q0.low)
                        for q1_bound, basis in ((q1,'visible_marker'),(inferred,'assuming_mass_closure')):
                            if q1_bound:
                                spread = (q1_bound.low-q2.high,q1_bound.high-q2.low)
                                diff_lo = max(0,spread[0],-spread[1])/total.high
                                diff_hi = max(abs(spread[0]),abs(spread[1]))/total.low
                            else:
                                diff_lo,diff_hi = 0,float('inf')
                            fails = (flow[1]<.98 or flow[0]>1.02 or p.low>pressure_cap*p_ref.high
                                     or diff_lo>imbalance_cap)
                            passes = (flow[0]>=.98 and flow[1]<=1.02 and p.high<=pressure_cap*p_ref.low
                                      and diff_hi<=imbalance_cap)
                            status = 'fail' if fails else 'pass' if passes else 'ambiguous'
                            q_pass = .98<=total.value/q0.value<=1.02 and p.value<=pressure_cap*p_ref.value
                            if not q_pass:
                                point_status = 'fail'
                            elif q1_bound is None:
                                point_status = 'ambiguous'
                            else:
                                point_status = ('pass' if abs(q1_bound.value-q2.value)<=imbalance_cap*total.value
                                                else 'fail')
                            decisions.append(dict(layout=site, angle_deg=angle, pressure_multiple=pressure_cap,
                                                  imbalance_cap_pct=int(100*imbalance_cap), flow_band=band,
                                                  branch1_basis=basis, point_status=point_status, status=status))
    save('measurements',rows)
    save('decisions',decisions)
    for site in LAYOUTS:
        group = [row for row in rows if row['layout']==site]
        flow = [float(row['q_total']) for row in group]
        pct = [float(row['total_over_open']) for row in group]
        residual = [abs(float(row['conservation_residual'])) for row in group if row['q1_visible']]
        miss1 = sum(row['proxy_n1_outside_digitization'] for row in group)
        miss2 = sum(row['proxy_n2_outside_digitization'] for row in group)
        print(f'{site} | {len(group)} angles, total {min(flow):.3f}–{max(flow):.3f} L/min, '
              f'{100*max(abs(p-1) for p in pct):.2f}% max change, '
              f'{len(residual)} visible branch triples, max closure deviation {max(residual):.3f} L/min, '
              f'{miss1}/{miss2} linear/quadratic proxy misses.')


if __name__ == '__main__':
    data = points(get_pdf())
    diagnostic(data)
    figure(data)
