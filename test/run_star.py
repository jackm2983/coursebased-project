"""monte carlo runs of the lorawan star over random topologies."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lorawan import simulate_star
from topology import pairwise_distances_m, random_topology

AREA_RADIUS_M = 1_500
NODE_COUNTS = (10, 30, 60, 100)
TRIALS = 50
INTERVAL_S = 600
OUT = Path(__file__).parent / 'results_star'


def run(us915):
    rng = np.random.default_rng(0)
    rows = []
    for node_count in NODE_COUNTS:
        for trial in range(TRIALS):
            positions = random_topology(node_count, AREA_RADIUS_M, rng)
            result = simulate_star(pairwise_distances_m(positions), INTERVAL_S, us915)
            table = pd.DataFrame(result).assign(node_count=node_count, trial=trial,
                                                variant='US915' if us915 else 'any SF')
            rows.append(table)
    return pd.concat(rows, ignore_index=True)


def plot_sf_map(out_path):
    # one example deployment, nodes colored by the sf they chose
    rng = np.random.default_rng(1)
    positions = random_topology(100, AREA_RADIUS_M, rng)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, us915 in zip(axes, (True, False)):
        result = simulate_star(pairwise_distances_m(positions), INTERVAL_S, us915)
        reachable = result['pdr'] >= 0.9
        sc = ax.scatter(positions[1:, 0] / 1000, positions[1:, 1] / 1000, c=result['sf'],
                        cmap='viridis', vmin=7, vmax=12, s=40,
                        edgecolors=np.where(reachable, 'none', 'red'), linewidths=1.5)
        ax.scatter(0, 0, marker='*', s=250, color='tab:red', zorder=3)
        ax.add_patch(plt.Circle((0, 0), AREA_RADIUS_M / 1000, fill=False, ls='--', color='0.5'))
        title = 'LoRaWAN US915 (SF7-SF10)' if us915 else 'Star with any SF (SF7-SF12)'
        ax.set(aspect='equal', xlabel='East-west (km)', ylabel='North-south (km)',
               title=f'{title}\nred outline = below 90% delivery')
        ax.grid(alpha=.3)
        fig.colorbar(sc, ax=ax, label='Spreading factor', shrink=.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_vs_distance(df, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    edges = np.linspace(0, AREA_RADIUS_M, 11)
    for variant, g in df.groupby('variant'):
        grouped = g.groupby(pd.cut(g.distance_m, edges), observed=True)
        x = [iv.mid / 1000 for iv in grouped.groups.keys()]
        axes[0].plot(x, grouped.pdr.mean(), marker='o', label=variant)
        axes[1].plot(x, grouped.energy_mj.sum() / grouped.pdr.sum(), marker='o', label=variant)
        axes[2].plot(x, grouped.node_power_mw.mean(), marker='o', label=variant)
    axes[0].set(xlabel='Distance from gateway (km)', ylabel='Packet delivery ratio', ylim=(0, 1.05),
                title='Delivery vs distance')
    axes[1].set(xlabel='Distance from gateway (km)', ylabel='Energy per delivered packet (mJ)',
                title='Uplink cycle energy above sleep\n(total energy / total delivered)')
    axes[2].set(xlabel='Distance from gateway (km)', ylabel='Average board power (mW)',
                title=f'Node average power, {INTERVAL_S // 60} min reporting')
    for ax in axes:
        ax.grid(alpha=.3, which='both')
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_vs_node_count(df, out_path):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for variant, g in df.groupby('variant'):
        per_trial = g.groupby(['node_count', 'trial']).pdr.mean().groupby('node_count')
        ax.plot(per_trial.median().index, per_trial.median(), marker='o', label=variant)
    ax.set(xlabel='Nodes in the same area', ylabel='Network packet delivery ratio', ylim=(0, 1.05),
           title=f'Star delivery vs node count ({INTERVAL_S // 60} min reporting)')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    df = pd.concat([run(True), run(False)], ignore_index=True)
    df.to_csv(OUT / 'star_results.csv', index=False)
    plot_sf_map(OUT / 'star_sf_map.png')
    plot_vs_distance(df, OUT / 'star_vs_distance.png')
    plot_vs_node_count(df, OUT / 'star_vs_node_count.png')
    summary = df.groupby(['variant', 'node_count']).agg(
        pdr=('pdr', 'mean'), cycle_energy_mj=('energy_mj', 'median'),
        node_power_mw=('node_power_mw', 'median'))
    print(summary.round(3).to_string())
    print(f'saved plots to {OUT}')
