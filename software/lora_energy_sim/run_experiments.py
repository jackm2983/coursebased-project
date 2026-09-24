"""star vs. combined star/mesh vs. meshtastic managed flood, over a fixed
large coverage area, evaluated by monte carlo over many random deployments.

answers the project's central question: for a large, fixed geographic
area, is a far-flung node better served transmitting directly to the
gateway at high spreading factor and power, or relaying through
intermediate nodes at more modest settings?
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lora_energy_sim.monte_carlo import run_trials
from lora_energy_sim.strategies import RadioSettings
from lora_energy_sim.plotting import plot_phy_grounding, plot_vs_distance, plot_vs_node_count


def summarize_by_distance_band(df, out):
    """near/mid/far breakdown: where does each strategy actually win?"""
    bands = ['near', 'mid', 'far']
    df = df.copy()
    df['band'] = __import__('pandas').qcut(df.radius_km, 3, labels=bands)
    medians = ['star_energy_mj', 'star_pdr', 'mesh_energy_mj', 'mesh_pdr',
               'mesh_hops', 'flood_energy_mj', 'flood_pdr']
    summary = df.groupby('band', observed=True)[medians].median().round(3)
    # energy medians above are conditioned on a route existing at all, so
    # report reachability alongside them rather than letting a low sample
    # of easy survivors read as a low-cost result.
    summary['star_feasible_rate'] = df.groupby('band', observed=True)['star_feasible'].mean().round(3)
    summary['mesh_feasible_rate'] = df.groupby('band', observed=True)['mesh_feasible'].mean().round(3)
    summary.to_csv(out / 'summary_by_distance_band.csv')
    print('\nmedian outcomes by distance band (near/mid/far from gateway):')
    print('(energy columns are conditioned on a route existing; see the feasible_rate columns)')
    print(summary.to_string())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results_monte_carlo')
    parser.add_argument('--node-counts', type=int, nargs='+', default=[10, 30, 60, 100])
    parser.add_argument('--area-radius-km', type=float, default=40.0,
                         help='radius of the fixed coverage area (default puts some nodes '
                              'beyond single-hop star range, which is the interesting regime)')
    parser.add_argument('--trials', type=int, default=25,
                         help='random topologies drawn per node count')
    parser.add_argument('--flood-repeats', type=int, default=5,
                         help='flood attempts averaged per node per trial')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    settings = RadioSettings()

    plot_phy_grounding(settings, out)

    df = run_trials(
        node_counts=args.node_counts,
        area_radius_m=args.area_radius_km * 1000,
        trials_per_setting=args.trials,
        seed=args.seed,
        flood_repeats=args.flood_repeats,
        settings=settings,
    )
    df.to_csv(out / 'monte_carlo_results.csv', index=False)

    plot_vs_distance(df, out)
    plot_vs_node_count(df, out)
    summarize_by_distance_band(df, out)

    print(f'\nwrote {len(df)} rows across {len(args.node_counts)} node counts to {out.resolve()}')


if __name__ == '__main__':
    main()
