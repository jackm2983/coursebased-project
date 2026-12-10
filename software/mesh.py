"""Mesh forwarding policies comparison.

Basic flooding: Every node relays every new packet once.
Meshtastic Managed Flooding:  weak-snr receivers relay first (for more distance) 
        and a waiting node cancels if it hears another relay of the same packet.
Airtime-aware forwarding: only nodes closer to the gateway (in
         expected airtime) relay, most progress first, and a waiting node
         cancels if it hears a relay at least as close as itself. If no
         closer node hears a relay, the nodes that did hear it relay instead.
         With gateway ack, the gateway answers the first copy it decodes with one short ack.
         Waiting relays that hear it cancel. the ack is never relayed. 

All three use the same preset, packet, power, and hop limit.

Every mesh node listens continuously. Each transmission costs extra above
listening. Receiving costs nothing extra, because listening and receiving
have the same power draw.
"""

import heapq
import math

import numpy as np

import phy as phy_model
from phy import Phy

POLICIES = ('basic', 'managed', 'airtime')

# meshtastic packet: 16-byte header, 4 bytes of protobuf, then the app payload
APP_PAYLOAD_BYTES = 10
HEADER_BYTES = 16
PROTOBUF_BYTES = 4
PAYLOAD_BYTES = HEADER_BYTES + PROTOBUF_BYTES + APP_PAYLOAD_BYTES
COST_FIELD_BYTES = 1                               # airtime policy carries the relay's cost
ACK_BYTES = HEADER_BYTES + 1                       # header plus an ack type byte
PREAMBLE_SYMBOLS = 16


BEACON_BYTES = HEADER_BYTES + COST_FIELD_BYTES
BEACON_INTERVAL_S = 3600
def beacon_timing():
    return (phy_model.airtime_s(LONG_FAST, BEACON_BYTES, PREAMBLE_SYMBOLS),
            phy_model.tx_extra_energy_j(LONG_FAST, BEACON_BYTES, PREAMBLE_SYMBOLS))



# long_fast preset at max power, hop limit 3 (up to 3 relays)
# LONG_FAST = Phy(sf=11, bw_khz=250.0, cr=1, tx_dbm=22)
# LONG_FAST = Phy(sf=9, bw_khz=250.0, cr=1, tx_dbm=22) # MEDIUM_FAST
LONG_FAST = Phy(sf=12, bw_khz=125.0, cr=1, tx_dbm=22) # LONG_SLOW

HOP_LIMIT = 3 # default is 3
MIN_LINK_PDR = 0.10  # links weaker than this are ignored when computing gateway cost


def payload_bytes(policy):
    return PAYLOAD_BYTES + (COST_FIELD_BYTES if policy == 'airtime' else 0)


def packet_timing(policy):
    size = payload_bytes(policy)
    return (phy_model.airtime_s(LONG_FAST, size, PREAMBLE_SYMBOLS),
            phy_model.tx_extra_energy_j(LONG_FAST, size, PREAMBLE_SYMBOLS))


def ack_timing():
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


def simulate_flood(source, margins, rng, policy='managed', cost=None, hop_limit=HOP_LIMIT,
                   success=None, ack=False):
    """one packet from source toward the gateway.

    the packet spreads one hop level at a time. within a level, waiting nodes
    transmit in policy order. a node waiting in this level, or queued for the
    next one, cancels when it hears a relay that makes its own redundant.
    with ack, the gateway answers the first copy it decodes with one ack, and
    waiting nodes that hear it cancel and treat the packet as seen.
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

            # new shadow fading for every link this transmission reaches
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
                key[eligible] = margin[eligible]        # weakest snr first
            queued |= eligible

            # one gateway ack per packet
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
                  margins=None, cost=None, ack=False, beacon_interval_s=None, collisions=False,
                  success=None, csma=False, dead=None):
    """per-node results for one topology.

    energy_mj is the transmission energy above listening, summed over every node that transmitted a packet.
    airtime_s is the channel airtime per packet, including gateway acks.
    node_power_mw is each node's average board power: listening plus its own
    transmissions and relays. gateway ack power not counted.
    """
    if margins is None:
        margins = margin_matrix_db(distances)
    airtime, tx_extra = packet_timing(policy)
    ack_airtime, ack_extra = ack_timing()
    if policy == 'airtime' and cost is None:
        cost = gateway_cost(margins, airtime)

    # failed relays, costs still computed with every node alive
    flood_margins = margins
    if dead is not None:
        flood_margins = margins.copy()
        flood_margins[:, dead] = -np.inf

    n = distances.shape[0]
    node_tx = np.zeros(n)
    pdr, energy, hops, transmissions, channel_airtime = [], [], [], [], []


    beacon_w = 0.0
    beacon_energy_per_report = 0.0
    beacon_airtime_per_report = 0.0
    if beacon_interval_s:
        beacon_airtime, beacon_extra = beacon_timing()
        beacon_w = beacon_extra / beacon_interval_s
        rounds_per_beacon = beacon_interval_s / interval_s
        beacon_energy_per_report = n * beacon_extra / rounds_per_beacon / (n - 1)
        beacon_airtime_per_report = n * beacon_airtime / rounds_per_beacon / (n - 1)

    # aloha per receiver, with csma only nodes hidden from the sender interfere
    if collisions:
        links = link_pdr_matrix(margins)
        interferers = 1 - links if csma else np.ones((n, n))
        np.fill_diagonal(interferers, 0)
        duty = np.zeros(n)
        duty[1:] = simulate_mesh(distances, rng, interval_s, policy, repeats, margins, cost, ack,
                                 beacon_interval_s, dead=dead)['tx_duty_cycle']
        for _ in range(5):
            trial_success = np.exp(-2 * (interferers @ (duty[:, None] * links)))
            new_duty = simulate_mesh(distances, rng, interval_s, policy, repeats, margins, cost, ack,
                                     beacon_interval_s, dead=dead, success=trial_success)['tx_duty_cycle']
            # damped update, flooding oscillates otherwise
            duty[1:] = 0.5 * duty[1:] + 0.5 * new_duty
        success = np.exp(-2 * (interferers @ (duty[:, None] * links)))

    for source in range(1, n):
        floods = [simulate_flood(source, flood_margins, rng, policy, cost, success=success, ack=ack) for _ in range(repeats)]
        tx = np.mean([f['tx_count'] for f in floods], axis=0)
        acks = np.mean([f['acks'] for f in floods])
        node_tx += tx
        delivered_hops = [f['hops'] for f in floods if f['delivered']]
        pdr.append(np.mean([f['delivered'] for f in floods]))
        # energy.append(tx.sum() * tx_extra)
        energy.append(tx.sum() * tx_extra + acks * ack_extra + beacon_energy_per_report)
        hops.append(np.mean(delivered_hops) if delivered_hops else np.nan)
        transmissions.append(tx.sum())
        # channel_airtime.append(tx.sum() * airtime + acks * ack_airtime)
        channel_airtime.append(tx.sum() * airtime + acks * ack_airtime + beacon_airtime_per_report)

    pdr = np.array(pdr)
    energy = np.array(energy)
    transmissions = np.array(transmissions)
    with np.errstate(divide='ignore', invalid='ignore'):
        energy_per_delivered = np.where(pdr > 0.01, energy / pdr, np.nan)

    # each node's transmissions per reporting round, as average power
    #node_power_w = phy_model.baseline_power_w(phy_model.BOARD_LISTEN_MA) + node_tx[1:] * tx_extra / interval_s
    node_power_w = (phy_model.baseline_power_w(phy_model.BOARD_LISTEN_MA) + node_tx[1:] * tx_extra / interval_s + beacon_w)
    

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
        'channel_load': (n - 1) * np.mean(channel_airtime) / interval_s,
    }