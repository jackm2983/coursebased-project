"""Monte carlo comparison of basic flooding, managed flooding, and airtime-aware forwarding."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mesh import BEACON_INTERVAL_S, gateway_cost, margin_matrix_db, packet_timing, simulate_flood, simulate_mesh
from topology import pairwise_distances_m, random_topology

AREA_RADIUS_M = 1_500
NODE_COUNTS = (10, 30, 60, 100)
TRIALS = 20
REPEATS = 10
DROPOUT = 0.0
INTERVAL_S = 600
OUT = Path(__file__).parent / 'results_mesh_no_collisions_longslow_3hop'

COLLISIONS = False
CSMA = True

VARIANTS = {
    'Basic flooding': ('basic', {}),
    'Managed flooding': ('managed', {}),
    'Airtime-aware': ('airtime', {}),
    'Airtime-aware + ACK': ('airtime', {'ack': True}),
}
COLORS = {
    'Basic flooding': '#cc79a7',
    'Managed flooding': '#009e73',
    'Airtime-aware': '#e69f00',
    'Airtime-aware + ACK': '#d55e00',
}


def run():
    rng = np.random.default_rng(0)
    dead_rng = np.random.default_rng(1)

    rows = []
    for node_count in NODE_COUNTS:
        for trial in range(TRIALS):
            distances = pairwise_distances_m(random_topology(node_count, AREA_RADIUS_M, rng))
            dead = dead_rng.random(node_count + 1) < DROPOUT
            dead[0] = False

            for name, (policy, opts) in VARIANTS.items():
                beacon_s = BEACON_INTERVAL_S if policy == 'airtime' else None
                result = simulate_mesh(distances, rng, INTERVAL_S, policy, REPEATS, 
                                       beacon_interval_s=beacon_s, collisions=COLLISIONS, csma=CSMA, dead=dead, **opts)
                rows.append(pd.DataFrame(result).assign(node_count=node_count, trial=trial, variant=name))
        print(f'{node_count} nodes done')
    return pd.concat(rows, ignore_index=True)

            


def plot_flood_example(out_path):
    # one far source and nodes relayed to the gateway
    rng = np.random.default_rng(3)
    positions = random_topology(60, AREA_RADIUS_M, rng)
    distances = pairwise_distances_m(positions)
    margins = margin_matrix_db(distances)
    cost = gateway_cost(margins, packet_timing('airtime')[0])
    source = int(np.argmax(distances[0, 1:])) + 1

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 12))
    for ax, (name, (policy, opts)) in zip(axes.flat, VARIANTS.items()):
        flood = simulate_flood(source, margins, np.random.default_rng(7), policy, cost, **opts)
        relayed = flood['tx_count'] > 0
        relayed[source] = False
        km = positions / 1000
        ax.scatter(km[1:, 0], km[1:, 1], color='0.75', s=30, label='Did not transmit')
        ax.scatter(km[relayed, 0], km[relayed, 1], color=COLORS[name], s=45, label='Relayed')
        ax.scatter(*km[source], marker='s', color='tab:blue', s=90, label='Source')
        ax.scatter(0, 0, marker='*', s=250, color='tab:red', zorder=3, label='Gateway')
        ax.add_patch(plt.Circle((0, 0), AREA_RADIUS_M / 1000, fill=False, ls='--', color='0.5'))
        title = f"{name}: {int(flood['tx_count'].sum())} transmissions"
        if flood['acks']:
            title += f" + {flood['acks']} ack"
        ax.set(aspect='equal', xlabel='East-west (km)', ylabel='North-south (km)', title=title)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)


def plot_vs_distance(df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    edges = np.linspace(0, AREA_RADIUS_M, 11)
    for name, g in df.groupby('variant'):
        grouped = g.groupby(pd.cut(g.distance_m, edges), observed=True)
        x = [iv.mid / 1000 for iv in grouped.groups.keys()]
        axes[0].plot(x, grouped.pdr.mean(), marker='o', color=COLORS[name], label=name)
        axes[1].plot(x, grouped.energy_mj.sum() / grouped.pdr.sum(), marker='o',
                     color=COLORS[name], label=name)
    axes[0].set(xlabel='Distance from gateway (km)', ylabel='Packet delivery ratio', ylim=(0, 1.05),
                title='Delivery vs distance')
    axes[1].set(xlabel='Distance from gateway (km)', ylabel='Energy per delivered packet (mJ)',
                yscale='log', title='TX energy above listening per delivered packet\n(total energy / total delivered)')
    for ax in axes:
        ax.grid(alpha=.3, which='both')
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_vs_node_count(df, out_path):
    per_trial = df.groupby(['variant', 'node_count', 'trial']).agg(
        pdr=('pdr', 'mean'), energy=('energy_mj', 'sum'), delivered=('pdr', 'sum'),
        transmissions=('transmissions', 'mean'), airtime=('airtime_s', 'mean'),
        power=('node_power_mw', 'mean')).reset_index()
    per_trial['energy_per_delivered'] = per_trial.energy / per_trial.delivered

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.2))
    panels = (('pdr', 'Network packet delivery ratio', 'linear', 'lower left'),
              ('energy_per_delivered', 'TX energy per delivered packet (mJ)', 'log', 'upper left'),
              ('airtime', 'Airtime per generated packet (s)', 'log', 'upper left'),
              ('power', 'Mean node board power (mW)', 'linear', 'upper left'))
    for ax, (col, ylabel, yscale, legend_loc) in zip(axes.flat, panels):
        for name, g in per_trial.groupby('variant'):
            stats = g.groupby('node_count')[col]
            med = stats.median()
            ax.plot(med.index, med, marker='o', color=COLORS[name], label=name)
            ax.fill_between(med.index, stats.quantile(.25), stats.quantile(.75), color=COLORS[name], alpha=.15)
        ax.set(xlabel='Nodes in the same area', ylabel=ylabel, yscale=yscale)
        ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=8, loc=legend_loc)
    axes[0, 0].set_ylim(0, 1.05)
    fig.suptitle('Median over Monte Carlo trials, shaded band = IQR', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    plot_flood_example(OUT / 'flood_example.png')
    df = run()
    df.to_csv(OUT / 'flood_results.csv', index=False)
    plot_vs_distance(df, OUT / 'flood_vs_distance.png')
    plot_vs_node_count(df, OUT / 'flood_vs_node_count.png')
    summary = df.groupby(['variant', 'node_count']).agg(
        pdr=('pdr', 'mean'), transmissions=('transmissions', 'mean'),
        airtime_s=('airtime_s', 'mean'), hops=('hops', 'mean'), node_power_mw=('node_power_mw', 'mean'))
    print(summary.round(3).to_string())
    print(f'saved plots to {OUT}')