"""meshtastic-style mesh: every packet is flooded toward the gateway."""

"""SNR-based wait: sorting the nodes in a level by frontier_margin, the margin at which each one heard the packet, weakest first. This stands in for Meshtastic’s shorter wait at lower SNR.
Skipping cancelled nodes: a node whose pending flag was cleared doesn’t transmit.
Cancellation: after each transmission, every node still waiting that heard it has its pending flag cleared. This is the line that makes it managed.
Duplicate check: seen tracks which nodes already have the packet, so only first copies join the next level.
Hop limit and gateway: the outer loop runs hop_limit + 1 levels, and the gateway is removed from the relays."""

import numpy as np

import phy as phy_model
from phy import Phy

# meshtastic packet: 16-byte header, ~4 bytes of protobuf, then the app payload
APP_PAYLOAD_BYTES = 10
HEADER_BYTES = 16
PROTOBUF_BYTES = 4
PAYLOAD_BYTES = HEADER_BYTES + PROTOBUF_BYTES + APP_PAYLOAD_BYTES
PREAMBLE_SYMBOLS = 16

# long_fast preset at max power, hop limit 3 (up to 3 relays)
# default meshtastic setting
LONG_FAST = Phy(sf=11, bw_khz=250.0, cr=1, tx_dbm=22)
HOP_LIMIT = 3

AIRTIME_S = phy_model.airtime_s(LONG_FAST, PAYLOAD_BYTES, PREAMBLE_SYMBOLS)
TX_ENERGY_J = phy_model.tx_energy_j(LONG_FAST, PAYLOAD_BYTES, PREAMBLE_SYMBOLS)
RX_ENERGY_J = phy_model.rx_energy_j(LONG_FAST, PAYLOAD_BYTES, PREAMBLE_SYMBOLS)


def margin_matrix_db(distances, config=LONG_FAST):
    # mean link margin for every node pair, before shadow fading
    n = distances.shape[0]
    margins = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            margins[i, j] = margins[j, i] = phy_model.link_margin_db(distances[i, j], config)
    return margins


def simulate_flood(source, margins, rng, managed=True, hop_limit=HOP_LIMIT, success=None):
    """one packet flooded from `source`. node 0 is the gateway.

    managed: receivers with weaker snr rebroadcast first, and a node cancels
    its rebroadcast if it hears another node relay the same packet first.
    basic: every node relays every new packet once.
    success[a, b] is an optional collision-survival probability (channel.py).
    """
    n = margins.shape[0]
    seen = np.zeros(n, dtype=bool)
    seen[source] = True
    tx_count = np.zeros(n)
    rx_count = np.zeros(n)
    frontier = np.array([source])
    frontier_margin = np.array([0.0])
    gateway_hops = None

    for level in range(hop_limit + 1):
        if frontier.size == 0:
            break
        if managed:
            frontier = frontier[np.argsort(frontier_margin)]
        pending = np.zeros(n, dtype=bool)
        pending[frontier] = True
        next_nodes, next_margins = [], []

        for sender in frontier:
            if not pending[sender]:
                continue
            pending[sender] = False
            tx_count[sender] += 1

            # fresh shadow fading draw for every link this transmission reaches
            margin = margins[sender] + rng.normal(0.0, phy_model.SHADOW_SIGMA_DB, n)
            heard = margin > 0
            if success is not None:
                heard &= rng.random(n) < success[sender]
            if managed:
                pending &= ~heard

            new = heard & ~seen
            seen |= new
            rx_count += new
            if new[0] and gateway_hops is None:
                gateway_hops = level + 1
            new[0] = False  # the gateway is the destination and never relays
            idx = np.flatnonzero(new)
            next_nodes.append(idx)
            next_margins.append(margin[idx])

        frontier = np.concatenate(next_nodes) if next_nodes else np.array([], dtype=int)
        frontier_margin = np.concatenate(next_margins) if next_margins else np.array([])

    return {'delivered': gateway_hops is not None, 'hops': gateway_hops,
            'tx_count': tx_count, 'rx_count': rx_count}


def simulate_mesh(distances, rng, interval_s=600, managed=True, repeats=5):
    """per-node results for one topology, same layout as lorawan.simulate_star.

    every node floods `repeats` packets. energy counts every transmission and
    each node's reception of a new copy. the gateway is mains powered, so its
    reception energy is not counted.
    """
    margins = margin_matrix_db(distances)
    n = distances.shape[0]
    node_tx = np.zeros(n)
    node_rx = np.zeros(n)
    pdr, energy, hops, transmissions = [], [], [], []

    for source in range(1, n):
        floods = [simulate_flood(source, margins, rng, managed) for _ in range(repeats)]
        tx = np.mean([f['tx_count'] for f in floods], axis=0)
        rx = np.mean([f['rx_count'] for f in floods], axis=0)
        rx[0] = 0.0
        node_tx += tx
        node_rx += rx
        delivered_hops = [f['hops'] for f in floods if f['delivered']]
        pdr.append(np.mean([f['delivered'] for f in floods]))
        energy.append(tx.sum() * TX_ENERGY_J + rx.sum() * RX_ENERGY_J)
        hops.append(np.mean(delivered_hops) if delivered_hops else np.nan)
        transmissions.append(tx.sum())

    pdr = np.array(pdr)
    energy = np.array(energy)
    with np.errstate(divide='ignore', invalid='ignore'):
        energy_per_delivered = np.where(pdr > 0.01, energy / pdr, np.nan)

    # node_tx is how often each node transmits per reporting round (one packet per source)
    return {
        'distance_m': distances[0, 1:],
        'pdr': pdr,
        'energy_mj': 1000 * energy,
        'energy_per_delivered_mj': 1000 * energy_per_delivered,
        'hops': np.array(hops),
        'transmissions': np.array(transmissions),
        'tx_duty_cycle': node_tx[1:] * AIRTIME_S / interval_s,
        'node_energy_mj_per_hour': 1000 * (node_tx[1:] * TX_ENERGY_J + node_rx[1:] * RX_ENERGY_J)
                                   * 3600 / interval_s,
    }