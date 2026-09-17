import math
import random

import matplotlib.pyplot as plt
import networkx as nx

NUM_RADIOS = 20
AREA_SIZE_M = 2000
MAX_LINK_RANGE_M = 500

random.seed(7)

positions = {0: (0, 0)}  # node 0 is the gateway

for node in range(1, NUM_RADIOS + 1):
    positions[node] = (
        random.uniform(0, AREA_SIZE_M),
        random.uniform(0, AREA_SIZE_M)
    )

def distance(node_a, node_b):
    x1, y1 = positions[node_a]
    x2, y2 = positions[node_b]
    return math.hypot(x2 - x1, y2 - y1)

mesh = nx.Graph()
mesh.add_nodes_from(positions)

for node_a in positions:
    for node_b in positions:
        if node_a >= node_b:
            continue

        if distance(node_a, node_b) <= MAX_LINK_RANGE_M:
            mesh.add_edge(node_a, node_b)

reachable = nx.node_connected_component(mesh, 0)

plt.figure(figsize=(8, 7))

for node_a, node_b in mesh.edges:
    x1, y1 = positions[node_a]
    x2, y2 = positions[node_b]
    plt.plot([x1, x2], [y1, y2], color="gray", alpha=0.6)

for node, (x, y) in positions.items():
    if node == 0:
        plt.scatter(x, y, s=180, c="gold", edgecolors="black", marker="s")
        plt.annotate("Gateway", (x, y), xytext=(6, 6),
                     textcoords="offset points")
    elif node in reachable:
        plt.scatter(x, y, s=70, c="tab:green", edgecolors="black")
        plt.annotate(str(node), (x, y), xytext=(4, 4),
                     textcoords="offset points")
    else:
        plt.scatter(x, y, s=70, c="tab:red", edgecolors="black")
        plt.annotate(str(node), (x, y), xytext=(4, 4),
                     textcoords="offset points")

plt.title("Multi-hop LoRa mesh network")
plt.xlabel("x position (m)")
plt.ylabel("y position (m)")
plt.gca().set_aspect("equal")
plt.grid()
plt.tight_layout()
plt.show()

print("Radios with a multi-hop path to gateway:", len(reachable) - 1)
print("Disconnected radios:", NUM_RADIOS - len(reachable) + 1)