"""lorawan star vs managed flooding vs airtime-aware forwarding on the same topologies.

per-packet energy counts only the energy above each node's own baseline,
which differs by protocol (sleep for the star, listening for the mesh).
node average power includes the baseline, so it is the fair comparison
between star and mesh.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lorawan import simulate_star
from mesh import margin_matrix_db, simulate_mesh
from topology import pairwise_distances_m, random_topology

AREA_RADIUS_M = 1_500
NODE_COUNTS = (10, 30, 60, 100)
TRIALS = 20
REPEATS = 5
INTERVAL_S = 600
BEACON_INTERVAL_S = 3600
OUT = Path(__file__).parent / 'results_compare'

# STRATEGIES = ('LoRaWAN US915', 'Star, any SF', 'Managed flooding', 'Airtime-aware', 'Airtime-aware + ACK')
# COLORS = {'LoRaWAN US915': '#0072b2', 'Star, any SF': '#56b4e9',
#           'Managed flooding': '#009e73', 'Airtime-aware': '#e69f00', 'Airtime-aware + ACK': "#A03F53"}
STRATEGIES = ('LoRaWAN US915', 'Star, any SF', 'Managed flooding', 'Airtime-aware')
COLORS = {'LoRaWAN US915': '#0072b2', 'Star, any SF': '#56b4e9',
          'Managed flooding': '#009e73', 'Airtime-aware': '#e69f00'}


def run():
    rng = np.random.default_rng(0)
    rows = []
    for node_count in NODE_COUNTS:
        for trial in range(TRIALS):
            distances = pairwise_distances_m(random_topology(node_count, AREA_RADIUS_M, rng))
            margins = margin_matrix_db(distances)
            results = {
                'LoRaWAN US915': simulate_star(distances, INTERVAL_S, us915=True),
                'Star, any SF': simulate_star(distances, INTERVAL_S, us915=False),
                'Managed flooding': simulate_mesh(distances, rng, INTERVAL_S, 'managed', REPEATS, margins),
                'Airtime-aware': simulate_mesh(distances, rng, INTERVAL_S, 'airtime', REPEATS, margins,
                                               beacon_interval_s=BEACON_INTERVAL_S),
                #'Airtime-aware + ACK': simulate_mesh(distances, rng, INTERVAL_S, 'airtime', REPEATS, margins,
                #                     beacon_interval_s=BEACON_INTERVAL_S, ack=True),
            }
            for name, r in results.items():
                rows.append({
                    'strategy': name, 'node_count': node_count, 'trial': trial,
                    'pdr': r['pdr'].mean(),
                    'energy_per_delivered_mj': r['energy_mj'].sum() / r['pdr'].sum(),
                    'median_power_mw': np.median(r['node_power_mw']),
                    'max_power_mw': r['node_power_mw'].max(),
                })
        print(f'{node_count} nodes done')
    return pd.DataFrame(rows)


def plot(df, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    panels = (('pdr', 'Network packet delivery ratio', 'linear'),
              ('energy_per_delivered_mj', 'Energy above baseline per delivered packet (mJ)', 'log'),
              ('median_power_mw', 'Node average board power (mW)', 'linear'))
    for ax, (col, ylabel, yscale) in zip(axes, panels):
        for name in STRATEGIES:
            stats = df[df.strategy == name].groupby('node_count')[col]
            med = stats.median()
            ax.plot(med.index, med, marker='o', color=COLORS[name], label=name)
            ax.fill_between(med.index, stats.quantile(.25), stats.quantile(.75), color=COLORS[name], alpha=.15)
            if col == 'median_power_mw':
                busiest = df[df.strategy == name].groupby('node_count').max_power_mw.median()
                ax.plot(busiest.index, busiest, ls=':', color=COLORS[name])
        ax.set(xlabel='Nodes in the same area', ylabel=ylabel, yscale=yscale)
        ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[2].set_ylim(0, None)
    axes[2].set_title('Solid = median node, dotted = busiest node', fontsize=9)
    fig.suptitle(f'Same topologies, {INTERVAL_S // 60} min reporting, board-level energy at 3.8 V '
                 f'(median over trials, shaded band = IQR)', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    df = run()
    df.to_csv(OUT / 'compare_results.csv', index=False)
    plot(df, OUT / 'compare_vs_node_count.png')
    summary = df.groupby(['strategy', 'node_count'])[
        ['pdr', 'energy_per_delivered_mj', 'median_power_mw', 'max_power_mw']].median()
    print(summary.round(2).to_string())
    print(f'saved plots to {OUT}')
