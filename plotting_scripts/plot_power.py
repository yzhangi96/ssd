"""Power plot."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plotting_helpers import RESULTS_DIR, FIGURES_DIR

METHODS = ['SSD', 'GL', 'SL']
COLORS = ['#1976B4', '#D77B21', '#8056A3']


def plot(results=RESULTS_DIR/'power/replicates.csv', output=FIGURES_DIR/'mixed_power.png'):
    results, output = Path(results), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with results.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    groups = defaultdict(list)
    for row in rows:
        key = int(row['m']), float(row['signal']), row['method']
        groups[key].append(row)
    sizes = sorted({key[0] for key in groups})
    trials = {int(row['trial']) for row in rows}
    rates, intervals = {}, {}
    for key, group in groups.items():
        rate = float(np.mean([int(row['reject_chi2']) for row in group]))
        z, count = 1.959963984540054, len(group)
        center = (rate+z*z/(2*count))/(1+z*z/count)
        half = z*np.sqrt(rate*(1-rate)/count+z*z/(4*count*count))/(1+z*z/count)
        rates[key] = rate
        intervals[key] = float(center-half), float(center+half)
    with plt.rc_context():
        plt.rcdefaults()
        plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 12,
                             'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10})
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
        for i, (method, color, marker) in enumerate(zip(METHODS, COLORS, ['o', 's', '^'])):
            for ax, signal in ((axes[0], .3), (axes[2], 0.)):
                points = np.array([rates[m, signal, method] for m in sizes])
                bounds = np.array([intervals[m, signal, method] for m in sizes])
                ax.errorbar(sizes, points, yerr=np.maximum(0, np.vstack([points-bounds[:, 0], bounds[:, 1]-points])),
                            color=color, marker=marker, label=method, capsize=3,
                            elinewidth=.8, linewidth=1.3)
            values = [[float(row['nuisance_risk']) for row in groups[m, 0., method]] for m in sizes]
            axes[1].boxplot(values, positions=np.array(sizes)+(i-1)*10, widths=8,
                patch_artist=False, showfliers=False, manage_ticks=False,
                boxprops=dict(color=color), medianprops=dict(color=color, linewidth=1.6),
                whiskerprops=dict(color=color), capprops=dict(color=color))
        axes[0].set(title='Empirical power', ylabel='Rejection proportion', ylim=(0, 1))
        axes[1].set(title='Nuisance contrast error', ylabel=r'$\|E\|_F^2$ under $H_0$')
        axes[2].set(title='Type 1 error', ylabel='Null rejection proportion',
                    ylim=(0, .25), yticks=np.arange(0, .251, .05))
        nominal = axes[2].axhline(.1, color='#666666', linestyle='--', linewidth=1.2,
                                 label=r'Nominal $\alpha=0.10$')
        axes[2].legend(handles=[nominal], frameon=False, loc='lower right')
        for ax in axes:
            ax.set_xticks(sizes)
            ax.set_xlabel('Nuisance-training sample size m')
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].legend(frameon=False)
        fig.tight_layout(w_pad=3)
        fig.savefig(output.with_suffix('.png'), dpi=240, bbox_inches='tight')
        plt.close(fig)
    with output.with_name(output.stem+'_rates.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['m', 'method', 'inference_n', 'trials', 'power', 'power_wilson95_low',
            'power_wilson95_high', 'type_i', 'type_i_wilson95_low', 'type_i_wilson95_high'])
        for m in sizes:
            for method in METHODS:
                writer.writerow([m, method, 500, len(trials), rates[m, .3, method], *intervals[m, .3, method],
                                 rates[m, 0., method], *intervals[m, 0., method]])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_DIR/'power/replicates.csv')
    parser.add_argument('--output', type=Path, default=FIGURES_DIR/'mixed_power.png')
    args = parser.parse_args()
    print(plot(args.results, args.output))


if __name__ == '__main__':
    main()
