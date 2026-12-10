"""Generates the map of nodes with uniform density based on a given radius, number of nodes, and seed."""

import numpy as np
import matplotlib.pyplot as plt

def random_topology(node_count: int, area_radius_m: float, 
                    rng: np.random.Generator) -> np.ndarray:
    # x/y coordinates in meters. uniform density around the circle
    radius = area_radius_m * np.sqrt(rng.random(node_count)) # get radius
    angle = rng.uniform(0.0, 2 * np.pi, node_count) # get angle
    nodes = np.column_stack((radius * np.cos(angle), radius * np.sin(angle))) # converts polar to cartesian
    return np.vstack(([[0.0, 0.0]], nodes))

# matrix of distances between all the points
def pairwise_distances_m(positions: np.ndarray) -> np.ndarray:
    diff = positions[:, None, :] - positions[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1)) # euclidian distances

def plot_topology(positions: np.ndarray, area_radius_m: float):
    # plot all the gateway and node positions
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
    radius_m = 1_500
    positions = random_topology(100, radius_m, np.random.default_rng(42))
    plot_topology(positions, radius_m)
    plt.show()