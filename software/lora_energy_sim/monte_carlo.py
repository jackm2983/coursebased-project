"""monte carlo comparison across random topologies.

for each trial: draw a random deployment, then evaluate all three
strategies (star, combined mesh, meshtastic flood) on that same
topology, so differences in the results reflect the strategy and not
sampling noise between separately-drawn topologies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .strategies import (RadioSettings, star_candidates, best_star_link,
                          combined_star_mesh_routes, simulate_flood)
from .topology import random_topology, pairwise_distances_m


def run_trials(node_counts, area_radius_m, trials_per_setting, seed=0,
               flood_repeats=5, settings=None):
    """one row per (node_count, trial, node) with all three strategies' outcomes."""
    settings = settings or RadioSettings()
    candidates = star_candidates()
    rows = []
    rng_master = np.random.default_rng(seed)

    for node_count in node_counts:
        for trial in range(trials_per_setting):
            rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            positions = random_topology(node_count, area_radius_m, rng)
            distances = pairwise_distances_m(positions)
            mesh_routes = combined_star_mesh_routes(distances, settings)

            for node in range(1, node_count + 1):
                radius_km = distances[node, 0] / 1000.0

                star = best_star_link(distances[node, 0], candidates, settings)
                if star:
                    _, star_phy, star_pdr, star_energy_attempt = star
                    star_energy_mj = 1000 * star_energy_attempt / star_pdr
                else:
                    star_phy, star_pdr, star_energy_mj = None, 0.0, np.nan

                route = mesh_routes.get(node)
                mesh_energy_mj = 1000 * route['cost_j'] if route else np.nan
                mesh_hops = route['hops'] if route else np.nan
                mesh_pdr = route['pdr'] if route else 0.0

                flood_outcomes = [simulate_flood(node, distances, rng, settings)
                                   for _ in range(flood_repeats)]
                flood_pdr = float(np.mean([o['delivered'] for o in flood_outcomes]))
                flood_energy_j = float(np.mean([o['energy_j'] for o in flood_outcomes]))
                flood_energy_mj = 1000 * flood_energy_j / max(flood_pdr, 1e-9)

                rows.append({
                    'node_count': node_count, 'trial': trial, 'node': node,
                    'radius_km': radius_km,
                    'star_sf': star_phy.sf if star_phy else np.nan,
                    'star_tx_dbm': star_phy.tx_dbm if star_phy else np.nan,
                    'star_pdr': star_pdr,
                    'star_energy_mj': star_energy_mj,
                    'star_feasible': star is not None,
                    'mesh_hops': mesh_hops,
                    'mesh_pdr': mesh_pdr,
                    'mesh_energy_mj': mesh_energy_mj,
                    'mesh_feasible': route is not None,
                    'flood_pdr': flood_pdr,
                    'flood_energy_mj': flood_energy_mj,
                })
    return pd.DataFrame(rows)
