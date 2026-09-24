"""three forwarding strategies compared against the same random topologies.

star  - every node talks directly to the gateway, choosing whichever sf,
        bandwidth, coding rate, and power minimizes its own expected
        energy per delivered packet. this mirrors a lorawan gateway,
        which demodulates every spreading factor in parallel, so each
        device's choice is independent of every other device's.

mesh  - nunez ochoa et al.'s combined strategy: a node may relay through
        a neighbor instead of going direct, whichever costs less end to
        end. mesh peers must share one radio configuration to hear each
        other at all (meshtastic requires identical region and modem
        preset settings within a mesh), so only tx power is optimized
        per hop, not sf/bw/cr.

flood - meshtastic's managed flooding as shipped: every node uses the
        same fixed configuration and power, and any node that hears a
        new packet relays it once, up to a hop limit.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from . import phy as phy_model
from .phy import Phy


@dataclass(frozen=True)
class RadioSettings:
    payload_bytes: int = 32
    preamble_symbols: int = 8
    reliability_target: float = 0.90
    airtime_weight_w: float = 0.02   # soft penalty discouraging very long airtime configs


TX_POWER_STEPS_DBM = (2, 5, 8, 11, 14, 17, 20, 22)  # sx1262 configurable steps

# meshtastic's default long-range preset (long_fast: sf11 / 250 khz / 4:5),
# used here by every mesh node so any two of them can hear each other.
MESH_SF, MESH_BW_KHZ, MESH_CR = 11, 250.0, 1
MESH_HOP_LIMIT = 3          # meshtastic default max_hops
FLOOD_TX_DBM = 22           # stock firmware runs at the radio's max legal power


def star_candidates():
    """the full configuration grid a node may pick from independently."""
    return [Phy(sf, bw, cr, power)
            for sf in range(7, 13)
            for bw in (125.0, 250.0, 500.0)
            for cr in (1, 2, 3, 4)
            for power in TX_POWER_STEPS_DBM]


def _edge_cost(distance_m, phy, settings):
    """expected energy to deliver one packet across a single hop, or None.

    a link is only usable if its expected delivery probability clears the
    reliability target. cost assumes the node retries this hop until it
    gets through, so expected energy scales as (per-attempt energy) / pdr.
    """
    pdr = phy_model.link_pdr(distance_m, phy)
    if pdr < settings.reliability_target:
        return None
    energy = (phy_model.tx_energy_j(phy, settings.payload_bytes, settings.preamble_symbols)
              + phy_model.rx_energy_j(phy, settings.payload_bytes, settings.preamble_symbols))
    penalty = settings.airtime_weight_w * phy_model.airtime_s(
        phy, settings.payload_bytes, settings.preamble_symbols)
    return (energy + penalty) / pdr, pdr, energy


def best_star_link(distance_m, candidates, settings):
    """cheapest direct-to-gateway config for one node: (cost, phy, pdr, energy) or None."""
    best = None
    for phy in candidates:
        result = _edge_cost(distance_m, phy, settings)
        if result is None:
            continue
        cost, pdr, energy = result
        if best is None or cost < best[0]:
            best = (cost, phy, pdr, energy)
    return best


def mesh_edge(distance_m, settings):
    """cheapest shared-config mesh link at this distance: same shape as best_star_link."""
    best = None
    for power in TX_POWER_STEPS_DBM:
        phy = Phy(MESH_SF, MESH_BW_KHZ, MESH_CR, power)
        result = _edge_cost(distance_m, phy, settings)
        if result is None:
            continue
        cost, pdr, energy = result
        if best is None or cost < best[0]:
            best = (cost, phy, pdr, energy)
    return best


def combined_star_mesh_routes(distances, settings):
    """dijkstra shortest path (by expected energy) from every node to the gateway.

    each edge is a feasible mesh link (shared config, tunable power); the
    gateway is node 0, so a one-hop path to it is the "star" option and a
    longer path is a relay chain. this is the nunez ochoa "combine both"
    strategy generalized to an arbitrary topology via a proper shortest
    path search, rather than assuming radial distance order equals hop
    order.
    """
    n = distances.shape[0]
    edge_cache = {}

    def edge(i, j):
        key = (min(i, j), max(i, j))
        if key not in edge_cache:
            edge_cache[key] = mesh_edge(distances[i, j], settings)
        return edge_cache[key]

    best_cost = {0: 0.0}
    parent = {}
    frontier = [(0.0, 0)]
    visited = set()
    while frontier:
        cost_so_far, node = heapq.heappop(frontier)
        if node in visited:
            continue
        visited.add(node)
        for other in range(n):
            if other == node or other in visited:
                continue
            link = edge(node, other)
            if link is None:
                continue
            total = cost_so_far + link[0]
            if total < best_cost.get(other, math.inf):
                best_cost[other] = total
                parent[other] = node
                heapq.heappush(frontier, (total, other))

    routes = {}
    for node in range(1, n):
        if node not in best_cost:
            routes[node] = None
            continue
        hops, current, pdr_product = 0, node, 1.0
        while current != 0:
            prev = parent[current]
            pdr_product *= edge(current, prev)[2]
            hops += 1
            current = prev
        routes[node] = {'cost_j': best_cost[node], 'hops': hops, 'pdr': pdr_product}
    return routes


def simulate_flood(source, distances, rng, settings,
                    hop_limit=MESH_HOP_LIMIT, tx_dbm=FLOOD_TX_DBM):
    """one packet's managed-flood journey from `source` toward the gateway.

    every node that hears a new packet relays it once, subject to the hop
    limit, matching meshtastic's managed flooding. returns whether the
    gateway heard it, how many hops that took, and the total number of
    relay transmissions: the redundancy cost flooding pays for not
    needing route discovery.
    """
    phy = Phy(MESH_SF, MESH_BW_KHZ, MESH_CR, tx_dbm)
    n = distances.shape[0]

    received = {source}
    frontier = {source}
    transmissions = 0
    gateway_hop = None
    for hop in range(1, hop_limit + 1):
        transmissions += len(frontier)
        new_frontier = set()
        for node in frontier:
            for other in range(n):
                if other in received or other in new_frontier:
                    continue
                if phy_model.draw_link_success(distances[node, other], phy, rng):
                    new_frontier.add(other)
        received |= new_frontier
        if 0 in new_frontier and gateway_hop is None:
            gateway_hop = hop
        frontier = new_frontier
        if not frontier:
            break

    delivered = 0 in received
    # every node in the deployment incurs a receive/cad-equivalent cost for
    # each transmission on the shared channel. this treats the channel as
    # fully broadcast rather than modeling each node's actual reception
    # range for the listening cost specifically, a simplification.
    tx_cost = transmissions * phy_model.tx_energy_j(
        phy, settings.payload_bytes, settings.preamble_symbols)
    rx_cost = transmissions * (n - 1) * phy_model.rx_energy_j(
        phy, settings.payload_bytes, settings.preamble_symbols)
    return {
        'delivered': delivered,
        'hops': gateway_hop,
        'transmissions': transmissions,
        'energy_j': tx_cost + rx_cost,
    }
