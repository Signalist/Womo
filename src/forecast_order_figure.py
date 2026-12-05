"""Plot measured archive prices for the same forecast choices and hourly arrivals."""
import json

import matplotlib.pyplot as plt

from forecast_suffix import OUT


def main():
    study = json.loads((OUT/'forecast_order_weather.json').read_text())
    audit = json.loads((OUT/'forecast_order_check.json').read_text())
    adaptive = study['policies']['adaptive']['paid']
    chronological = study['policies']['123']['paid']
    crossing = audit['crossover_stamp_fraction_adaptive_vs_chronological']

    fig, ax = plt.subplots(figsize=(3.3, 2.05))
    ax.plot([0, 1], [adaptive, audit['archive_cost_with_uncached_predecessor_timestamps']['adaptive']],
            color='#1c5982',lw=1.9,label='Response-dependent order')
    ax.axhline(chronological,color='#464646',lw=1.4,ls='--',label='Chronological order')
    ax.plot([0, 1], [study['minimum'],audit['raw_per_arrival_hindsight_minimum']],
            color='#9e482c',lw=1.6,ls=':',label='Any-order lower bound')
    ax.plot(crossing, chronological,'o',color='#1c5982',ms=3)
    ax.annotate(f'{crossing:.2f}',(crossing, chronological),xytext=(0,5),
                textcoords='offset points',ha='center',fontsize=7)
    ax.set(xlim=(0,1),ylim=(15800,27500),yticks=[17000,20000,23000,26000])
    ax.set_yticklabels(['17k','20k','23k','26k'])
    ax.set_xlabel('Predecessor timestamp cost / packet cost',fontsize=8)
    ax.set_ylabel('Optional retrieval cost',fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(loc='upper left',frameon=False,fontsize=6.4,handlelength=2)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(pad=.5)
    fig.savefig(OUT/'forecast_order_price.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    main()
