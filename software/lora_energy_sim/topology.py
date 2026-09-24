"""random node placement for monte carlo trials.

the gateway sits at the center of a fixed, given coverage area, which is
the scenario the project asks about: the area is fixed and large, and
node count is what varies. nodes are placed uniformly at random over
that disk so repeated trials sample different, unbiased deployments
instead of relying on one hand-placed map.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def random_topology(node_count: int, area_radius_m: float,
                     rng: np.random.Generator) -> np.ndarray:
    """positions for `node_count` non-gateway nodes plus the gateway at index 0.

    returns an (node_count + 1, 2) array of x/y coordinates in meters.
    sampling radius as area_radius_m * sqrt(uniform) gives a uniform
    density over the disk rather than clustering points near the center.
    """
    radius = area_radius_m * np.sqrt(rng.random(node_count))
    angle = rng.uniform(0.0, 2 * np.pi, node_count)
    nodes = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    return np.vstack(([[0.0, 0.0]], nodes))


def pairwise_distances_m(positions: np.ndarray) -> np.ndarray:
    diff = positions[:, None, :] - positions[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def plot_topology(positions: np.ndarray, area_radius_m: float):
    """plot gateway and node positions within the coverage area."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(positions[1:, 0] / 1000, positions[1:, 1] / 1000,
               label='Nodes', alpha=0.8)
    ax.scatter(positions[0, 0] / 1000, positions[0, 1] / 1000,
               marker='*', s=180, color='tab:red', label='Gateway', zorder=3)
    boundary = plt.Circle((0, 0), area_radius_m / 1000,
                          fill=False, linestyle='--', color='0.5',
                          label='Coverage boundary')
    ax.add_patch(boundary)
    limit_km = area_radius_m / 1000 * 1.05
    ax.set(xlim=(-limit_km, limit_km), ylim=(-limit_km, limit_km),
           aspect='equal', xlabel='East-west distance (km)',
           ylabel='North-south distance (km)',
           title=f'Random topology ({len(positions) - 1} nodes)')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax


if __name__ == '__main__':
    radius_m = 40_000
    positions = random_topology(100, radius_m, np.random.default_rng(42))
    plot_topology(positions, radius_m)
    plt.show()
