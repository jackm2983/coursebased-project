import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

FREQ_MHZ = 915.0
VOLTAGE_V = 3.3
PAYLOAD_BYTES = 16
PREAMBLE_SYMBOLS = 16

# Replace these estimates with your measured T-Beam board current values.
TX_CURRENT_MA = {
    2: 31,
    10: 34,
    14: 45,
    17: 62,
    20: 95,
    22: 118
}

RX_CURRENT_MA = 6.0
STARTUP_ENERGY_J = 0.003

def fspl_db(distance_m, frequency_mhz=FREQ_MHZ):
    distance_km = max(distance_m / 1000.0, 0.001)
    return 32.44 + 20 * math.log10(frequency_mhz) + 20 * math.log10(distance_km)

def lora_sensitivity_dbm(sf, bw_khz, cr_denom):
    # First-pass model. Replace with SX1262 datasheet values later.
    return (
        -123.0
        - 2.5 * (sf - 7)
        - 3.0 * math.log2(bw_khz / 125.0)
        - 0.5 * (cr_denom - 5)
    )

def airtime_s(payload_bytes, sf, bw_khz, cr_denom,
               preamble_symbols=PREAMBLE_SYMBOLS):
    bw_hz = bw_khz * 1000.0
    symbol_time = (2 ** sf) / bw_hz

    low_data_rate_opt = 1 if symbol_time >= 0.016 else 0
    cr_index = cr_denom - 4  # 4/5 -> 1, 4/8 -> 4

    payload_symbols = 8 + max(
        math.ceil(
            (8 * payload_bytes - 4 * sf + 28 + 16)
            / (4 * (sf - 2 * low_data_rate_opt))
        ) * (cr_index + 4),
        0
    )

    preamble_time = (preamble_symbols + 4.25) * symbol_time
    payload_time = payload_symbols * symbol_time

    return preamble_time + payload_time

def tx_energy_j(tx_power_dbm, toa_s):
    current_a = TX_CURRENT_MA[tx_power_dbm] / 1000.0
    return VOLTAGE_V * current_a * toa_s + STARTUP_ENERGY_J

def rx_energy_j(toa_s):
    current_a = RX_CURRENT_MA / 1000.0
    return VOLTAGE_V * current_a * toa_s

def packet_success_probability(margin_db):
    # Smooth link reliability model.
    return 1.0 / (1.0 + math.exp(-(margin_db - 3.0) / 2.0))

def evaluate_link(distance_m, sf, bw_khz, cr_denom, tx_power_dbm,
                  extra_path_loss_db=20.0):
    rssi_dbm = tx_power_dbm - fspl_db(distance_m) - extra_path_loss_db
    sensitivity_dbm = lora_sensitivity_dbm(sf, bw_khz, cr_denom)
    margin_db = rssi_dbm - sensitivity_dbm
    success_probability = packet_success_probability(margin_db)

    toa_s = airtime_s(PAYLOAD_BYTES, sf, bw_khz, cr_denom)
    one_attempt_energy_j = tx_energy_j(tx_power_dbm, toa_s) + rx_energy_j(toa_s)

    return {
        "rssi_dbm": rssi_dbm,
        "margin_db": margin_db,
        "success_probability": success_probability,
        "toa_s": toa_s,
        "expected_energy_j": one_attempt_energy_j / success_probability
    }

def generate_nodes(num_radios, area_side_m=30000, seed=7):
    rng = np.random.default_rng(seed)

    positions = {0: np.array([0.0, 0.0])}  # gateway
    for node in range(1, num_radios + 1):
        positions[node] = rng.uniform(0, area_side_m, size=2)

    return positions

def distance_between(positions, node_a, node_b):
    return np.linalg.norm(positions[node_a] - positions[node_b])

def build_mesh_graph(positions, sf, bw_khz, cr_denom, tx_power_dbm):
    graph = nx.Graph()
    graph.add_nodes_from(positions.keys())

    nodes = list(positions.keys())

    for i, node_a in enumerate(nodes):
        for node_b in nodes[i + 1:]:
            distance_m = distance_between(positions, node_a, node_b)

            link = evaluate_link(
                distance_m,
                sf,
                bw_khz,
                cr_denom,
                tx_power_dbm
            )

            # Require at least 70% predicted one-shot packet success.
            if link["success_probability"] >= 0.70:
                graph.add_edge(
                    node_a,
                    node_b,
                    energy=link["expected_energy_j"],
                    distance_m=distance_m,
                    rssi_dbm=link["rssi_dbm"],
                    margin_db=link["margin_db"],
                    p_success=link["success_probability"]
                )

    return graph

def evaluate_star(positions, sf, bw_khz, cr_denom, tx_power_dbm):
    delivered_energies = []

    for node in range(1, len(positions)):
        distance_m = distance_between(positions, 0, node)

        link = evaluate_link(
            distance_m,
            sf,
            bw_khz,
            cr_denom,
            tx_power_dbm
        )

        if link["success_probability"] >= 0.70:
            delivered_energies.append(link["expected_energy_j"])

    return {
        "reachable_nodes": len(delivered_energies),
        "mean_energy_j_per_packet": (
            np.mean(delivered_energies) if delivered_energies else np.nan
        )
    }

def evaluate_mesh(positions, sf, bw_khz, cr_denom, tx_power_dbm):
    graph = build_mesh_graph(
        positions,
        sf,
        bw_khz,
        cr_denom,
        tx_power_dbm
    )

    path_costs = nx.single_source_dijkstra_path_length(
        graph,
        source=0,
        weight="energy"
    )

    delivered_energies = [
        path_costs[node]
        for node in range(1, len(positions))
        if node in path_costs
    ]

    return {
        "graph": graph,
        "reachable_nodes": len(delivered_energies),
        "mean_energy_j_per_packet": (
            np.mean(delivered_energies) if delivered_energies else np.nan
        )
    }

positions = generate_nodes(num_radios=30, area_side_m=30000)

sf = 9
bw_khz = 125.0
cr_denom = 6
tx_power_dbm = 14

star = evaluate_star(positions, sf, bw_khz, cr_denom, tx_power_dbm)
mesh = evaluate_mesh(positions, sf, bw_khz, cr_denom, tx_power_dbm)

print("Star topology")
print(star)

print("\nMesh topology")
print({
    "reachable_nodes": mesh["reachable_nodes"],
    "mean_energy_j_per_packet": mesh["mean_energy_j_per_packet"]
})