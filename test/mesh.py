"""mesh forwarding policies over a meshtastic-style network.

basic    every node relays every new packet once
managed  meshtastic managed flooding: weak-snr receivers relay first, and a
         waiting node cancels if it hears another relay of the same packet
airtime  airtime-aware forwarding: only nodes closer to the gateway (in
         expected airtime) relay, most progress first, and a waiting node
         cancels if it hears a relay at least as close as itself. if no
         closer node hears a relay, the nodes that did hear it relay instead

airtime option
ack      the gateway answers the first copy it decodes with one short ack.
         waiting relays that hear it cancel. the ack is never relayed

all three use the same preset, packet, power, and hop limit.

energy is board level. every mesh node listens continuously, so its
baseline is the listening current. each transmission costs the extra above
listening. receiving costs nothing extra, since the board draws the same
current whether or not a packet is arriving.
"""

import heapq
import math

import numpy as np

import phy as phy_model
from phy import Phy

POLICIES = ('basic', 'managed', 'airtime')

# meshtastic packet: 16-byte header, ~4 bytes of protobuf, then the app payload
APP_PAYLOAD_BYTES = 10
HEADER_BYTES = 16
PROTOBUF_BYTES = 4
PAYLOAD_BYTES = HEADER_BYTES + PROTOBUF_BYTES + APP_PAYLOAD_BYTES
COST_FIELD_BYTES = 1                               # airtime policy carries the relay's cost
BEACON_BYTES = HEADER_BYTES + PROTOBUF_BYTES + 2   # gateway beacon with a 2-byte cost
ACK_BYTES = HEADER_BYTES + 1                       # header plus an ack type byte
PREAMBLE_SYMBOLS = 16

# long_fast preset at max power, hop limit 3 (up to 3 relays)
LONG_FAST = Phy(sf=11, bw_khz=250.0, cr=1, tx_dbm=22)

# SHORT_TURBO = Phy(sf=7, bw_khz=500.0, cr=1, tx_dbm=22)


HOP_LIMIT = 3
MIN_LINK_PDR = 0.10  # links weaker than this are ignored when computing gateway cost


def payload_bytes(policy):
    return PAYLOAD_BYTES + (COST_FIELD_BYTES if policy == 'airtime' else 0)


def packet_timing(policy):
    """(airtime_s, tx_extra_energy_j) for one packet under this policy."""
    size = payload_bytes(policy)
    return (phy_model.airtime_s(LONG_FAST, size, PREAMBLE_SYMBOLS),
            phy_model.tx_extra_energy_j(LONG_FAST, size, PREAMBLE_SYMBOLS))


def beacon_timing():
    """(airtime_s, tx_extra_energy_j) for one gateway beacon."""
    return (phy_model.airtime_s(LONG_FAST, BEACON_BYTES, PREAMBLE_SYMBOLS),
            phy_model.tx_extra_energy_j(LONG_FAST, BEACON_BYTES, PREAMBLE_SYMBOLS))


def ack_timing():
    """(airtime_s, tx_extra_energy_j) for one gateway ack."""
    return (phy_model.airtime_s(LONG_FAST, ACK_BYTES, PREAMBLE_SYMBOLS),
            phy_model.tx_extra_energy_j(LONG_FAST, ACK_BYTES, PREAMBLE_SYMBOLS))


def margin_matrix_db(distances, config=LONG_FAST):
    # mean link margin for every node pair, before shadow fading
    n = distances.shape[0]
    margins = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            margins[i, j] = margins[j, i] = phy_model.link_margin_db(distances[i, j], config)
    return margins


def link_pdr_matrix(margins):
    # mean link delivery probability for every node pair
    n = margins.shape[0]
    pdr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                pdr[i, j] = 0.5 * (1.0 + math.erf(margins[i, j] / (phy_model.SHADOW_SIGMA_DB * math.sqrt(2))))
    return pdr


def gateway_cost(margins, airtime_s):
    """expected airtime from each node to the gateway (node 0), in seconds.

    link cost is airtime / link pdr, the expected airtime to get one packet
    across. a node's cost is the cheapest sum over any path to the gateway.
    this is the value a gateway beacon flood converges to, computed directly.
    nodes with no usable path get infinity.
    """
    n = margins.shape[0]
    pdr = link_pdr_matrix(margins)
    cost = np.full(n, np.inf)
    cost[0] = 0.0
    done = np.zeros(n, dtype=bool)
    heap = [(0.0, 0)]
    while heap:
        c, node = heapq.heappop(heap)
        if done[node]:
            continue
        done[node] = True
        for other in np.flatnonzero((pdr[node] >= MIN_LINK_PDR) & ~done):
            candidate = c + airtime_s / pdr[node, other]
            if candidate < cost[other]:
                cost[other] = candidate
                heapq.heappush(heap, (candidate, other))
    return cost


def beacon_round(margins, rng, airtime_s):
    """one gateway beacon flood that teaches every node its cost to the gateway.

    the gateway beacons cost 0. a node that hears a beacon estimates the link
    from its snr (the mean link pdr here) and keeps the cheapest cost it has
    heard. nodes beacon once, in order of cost, the way a cost-scaled wait
    would order them. every link gets a fresh fading draw, so nodes only
    learn from beacons they actually decode. returns the learned cost and
    per-node transmissions for this round.
    """
    n = margins.shape[0]
    pdr = link_pdr_matrix(margins)
    cost = np.full(n, np.inf)
    cost[0] = 0.0
    sent = np.zeros(n, dtype=bool)
    tx = np.zeros(n)
    heap = [(0.0, 0)]
    while heap:
        c, node = heapq.heappop(heap)
        if sent[node] or c > cost[node]:
            continue
        sent[node] = True
        tx[node] += 1
        heard = margins[node] + rng.normal(0.0, phy_model.SHADOW_SIGMA_DB, n) > 0
        heard[node] = False
        for other in np.flatnonzero(heard & ~sent & (pdr[node] >= MIN_LINK_PDR)):
            candidate = c + airtime_s / pdr[node, other]
            if candidate < cost[other]:
                cost[other] = candidate
                heapq.heappush(heap, (candidate, other))
    return cost, tx


def simulate_flood(source, margins, rng, policy='managed', cost=None, hop_limit=HOP_LIMIT,
                   success=None, ack=False):
    """one packet from `source` toward the gateway (node 0) under `policy`.

    the packet spreads one hop level at a time. within a level, waiting nodes
    transmit in policy order. a node waiting in this level, or queued for the
    next one, cancels when it hears a relay that makes its own redundant.
    with ack, the gateway answers the first copy it decodes with one ack, and
    waiting nodes that hear it cancel and treat the packet as seen.
    success[a, b] is an optional collision-survival probability (channel.py).
    """
    if policy == 'airtime' and cost is None:
        raise ValueError('airtime policy needs gateway cost')
    if ack and policy != 'airtime':
        raise ValueError('ack is only defined for the airtime policy')
    n = margins.shape[0]
    seen = np.zeros(n, dtype=bool)
    seen[source] = True
    tx_count = np.zeros(n)
    rx_count = np.zeros(n)
    frontier = np.array([source])
    gateway_hops = None
    acks = 0

    for level in range(hop_limit + 1):
        if frontier.size == 0:
            break
        pending = np.zeros(n, dtype=bool)
        pending[frontier] = True
        queued = np.zeros(n, dtype=bool)
        fallback = np.zeros(n, dtype=bool)
        key = np.full(n, np.inf)

        for sender in frontier:
            if not pending[sender]:
                continue
            pending[sender] = False
            tx_count[sender] += 1

            # fresh shadow fading draw for every link this transmission reaches
            margin = margins[sender] + rng.normal(0.0, phy_model.SHADOW_SIGMA_DB, n)
            heard = margin > 0
            heard[sender] = False
            if success is not None:
                heard &= rng.random(n) < success[sender]

            # waiting nodes that this relay makes redundant cancel
            if policy == 'managed':
                cancel = heard & seen
            elif policy == 'airtime':
                cancel = heard & (cost >= cost[sender])
            else:
                cancel = np.zeros(n, dtype=bool)
            pending &= ~cancel
            queued &= ~cancel

            new = heard & ~seen
            seen |= new
            rx_count += new
            delivered_now = bool(new[0])
            if delivered_now and gateway_hops is None:
                gateway_hops = level + 1
            new[0] = False  # the gateway is the destination and never relays

            if policy == 'airtime':
                eligible = new & (cost < cost[sender])
                fallback |= new & ~eligible
                key[eligible] = cost[eligible]          # most progress first
            else:
                eligible = new
                key[eligible] = margin[eligible]        # weakest snr first (basic ignores order)
            queued |= eligible

            # one gateway ack per packet, heard with its own fading draw, never relayed
            if ack and delivered_now:
                ack_heard = margins[0] + rng.normal(0.0, phy_model.SHADOW_SIGMA_DB, n) > 0
                ack_heard[0] = False
                if success is not None:
                    ack_heard &= rng.random(n) < success[0]
                pending &= ~ack_heard
                queued &= ~ack_heard
                fallback &= ~ack_heard
                seen |= ack_heard
                acks += 1

        frontier = np.flatnonzero(queued)
        if policy == 'airtime' and frontier.size == 0 and gateway_hops is None:
            frontier = np.flatnonzero(fallback)
            key[frontier] = cost[frontier]
        if policy != 'basic':
            frontier = frontier[np.argsort(key[frontier], kind='stable')]

    return {'delivered': gateway_hops is not None, 'hops': gateway_hops,
            'tx_count': tx_count, 'rx_count': rx_count, 'acks': acks}


def simulate_mesh(distances, rng, interval_s=600, policy='managed', repeats=5,
                  margins=None, cost=None, beacon_interval_s=3600, ack=False):
    """per-node results for one topology, same layout as lorawan.simulate_star.

    every node sends `repeats` packets. energy_mj is the transmission energy
    above listening, summed over every node that transmitted a packet.
    airtime_s is the channel airtime per packet, including gateway acks.
    node_power_mw is each node's average board power: listening plus its own
    transmissions and relays, plus one gateway beacon per beacon interval
    for the airtime policy. gateway ack energy is not charged to any node.
    if no cost is given, the airtime policy uses the converged cost from
    gateway_cost.
    """
    if margins is None:
        margins = margin_matrix_db(distances)
    airtime, tx_extra = packet_timing(policy)
    ack_airtime = ack_timing()[0]
    if policy == 'airtime' and cost is None:
        cost = gateway_cost(margins, airtime)
    n = distances.shape[0]
    node_tx = np.zeros(n)
    pdr, energy, hops, transmissions, channel_airtime = [], [], [], [], []

    for source in range(1, n):
        floods = [simulate_flood(source, margins, rng, policy, cost, ack=ack) for _ in range(repeats)]
        tx = np.mean([f['tx_count'] for f in floods], axis=0)
        acks = np.mean([f['acks'] for f in floods])
        node_tx += tx
        delivered_hops = [f['hops'] for f in floods if f['delivered']]
        pdr.append(np.mean([f['delivered'] for f in floods]))
        energy.append(tx.sum() * tx_extra)
        hops.append(np.mean(delivered_hops) if delivered_hops else np.nan)
        transmissions.append(tx.sum())
        channel_airtime.append(tx.sum() * airtime + acks * ack_airtime)

    pdr = np.array(pdr)
    energy = np.array(energy)
    transmissions = np.array(transmissions)
    with np.errstate(divide='ignore', invalid='ignore'):
        energy_per_delivered = np.where(pdr > 0.01, energy / pdr, np.nan)

    # each node's transmissions per reporting round, as average power
    node_power_w = phy_model.baseline_power_w(phy_model.BOARD_LISTEN_MA) + node_tx[1:] * tx_extra / interval_s
    if policy == 'airtime':
        node_power_w = node_power_w + beacon_timing()[1] / beacon_interval_s

    return {
        'distance_m': distances[0, 1:],
        'pdr': pdr,
        'energy_mj': 1000 * energy,
        'energy_per_delivered_mj': 1000 * energy_per_delivered,
        'hops': np.array(hops),
        'transmissions': transmissions,
        'airtime_s': np.array(channel_airtime),
        'tx_duty_cycle': node_tx[1:] * airtime / interval_s,
        'node_power_mw': 1000 * node_power_w,
    }