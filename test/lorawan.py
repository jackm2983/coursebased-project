"""Lorawan star network: every node uplinks straight to the gateway.

A node sleeps between uplinks, and each uplink costs a transmit cycle: 
radio preparation, then transmission, then the mcu waiting through both receive windows. 
Based on Casals et al. 2017."""

import numpy as np

import phy as phy_model
from phy import Phy

# lorawan 1.0.4 packet: mhdr 1, devaddr 4, fctrl 1, fcnt 2, fport 1, mic 4
APP_PAYLOAD_BYTES = 10
LORAWAN_OVERHEAD_BYTES = 13
PAYLOAD_BYTES = LORAWAN_OVERHEAD_BYTES + APP_PAYLOAD_BYTES
PREAMBLE_SYMBOLS = 8

# us915 uplink data rates
# dr0-dr3 are sf10-sf7 at 125 khz, dr4 is sf8 at 500 khz
US915_UPLINK = ((10, 125.0), (9, 125.0), (8, 125.0), (7, 125.0), (8, 500.0))
US915_MAX_DWELL_S = 0.4
US915_UPLINK_CHANNELS = 8      # one sub-band of a us915 gateway
LORAWAN_CR = 1                 # coding rate fixed at 4/5

TX_POWERS_DBM = (2, 5, 8, 11, 14, 17, 20, 22)
RELIABILITY_TARGET = 0.90

# Casals LoraWAN transmit timings.
PREP_S = 0.025                 # radio wake and configuration before tx
RECEIVE_DELAY2_S = 2.0         # rx2 opens 2 s after the uplink ends
RX_WINDOW_SYMBOLS = 8
RX2_WINDOW_S = RX_WINDOW_SYMBOLS * phy_model.symbol_duration_s(12, 500.0)  # dr8: sf12, 500 khz


def airtime_s(config):
    return phy_model.airtime_s(config, PAYLOAD_BYTES, PREAMBLE_SYMBOLS)


def cycle_extra_energy_j(config):
    # one uplink cycle: tx, then the mcu busy from
    # preparation through the end of the second receive window
    tx = phy_model.tx_extra_energy_j(config, PAYLOAD_BYTES, PREAMBLE_SYMBOLS,
                                      baseline_ma=phy_model.BOARD_SLEEP_MA)
    awake_s = PREP_S + RECEIVE_DELAY2_S + RX2_WINDOW_S
    awake = phy_model.state_energy_j(phy_model.BOARD_ACTIVE_MA - phy_model.BOARD_SLEEP_MA, awake_s)
    return tx + awake


def candidate_configs(us915=True):
    # us915 limits uplinks to dr0-dr4 and a 400 ms dwell time. us915=False
    # allows any sf/bw/cr
    if not us915:
        return [Phy(sf, bw, cr, p) for sf in range(7, 13) for bw in (125.0, 250.0, 500.0)
                for cr in (1, 2, 3, 4) for p in TX_POWERS_DBM]
    configs = [Phy(sf, bw, LORAWAN_CR, p) for sf, bw in US915_UPLINK for p in TX_POWERS_DBM]
    return [c for c in configs if airtime_s(c) <= US915_MAX_DWELL_S]


def choose_config(distance_m, configs):
    # lowest cycle energy meeting the reliability target,
    # otherwise the most reliable option available
    reliable = [c for c in configs if phy_model.link_pdr(distance_m, c) >= RELIABILITY_TARGET]
    if reliable:
        return min(reliable, key=cycle_extra_energy_j)
    return max(configs, key=lambda c: (phy_model.link_pdr(distance_m, c), -c.tx_dbm))


def aloha_success(configs, interval_s, channels=US915_UPLINK_CHANNELS):
    # nodes are simulated one by one, but want to account for collisions.
    # pure aloha. only same sf and bw uplinks collide.
    # collision probability determined from given how many other nodes share this SF and channel, 
    # and how long their packets are.
    # (link success probability times collision survival probability).
    load = np.array([airtime_s(c) / interval_s for c in configs]) / channels
    keys = [(c.sf, c.bw_khz) for c in configs]
    success = np.ones(len(configs))
    for key in set(keys):
        same = np.array([k == key for k in keys])
        others = load[same].sum() - load[same]
        success[same] = np.exp(-2 * others)
    return success


def simulate_star(distances, interval_s=600, us915=True):
    options = candidate_configs(us915)
    node_dist = distances[0, 1:]
    configs = [choose_config(d, options) for d in node_dist]

    link = np.array([phy_model.link_pdr(d, c) for d, c in zip(node_dist, configs)])
    pdr = link * aloha_success(configs, interval_s)
    energy = np.array([cycle_extra_energy_j(c) for c in configs])

    with np.errstate(divide='ignore', invalid='ignore'):
        energy_per_delivered = np.where(pdr > 0.01, energy / pdr, np.nan)

    node_power_w = phy_model.baseline_power_w(phy_model.BOARD_SLEEP_MA) + energy / interval_s

    return {
        'distance_m': node_dist,
        'sf': np.array([c.sf for c in configs]),
        'bw_khz': np.array([c.bw_khz for c in configs]),
        'tx_dbm': np.array([c.tx_dbm for c in configs]),
        'pdr': pdr,
        'energy_mj': 1000 * energy,
        'energy_per_delivered_mj': 1000 * energy_per_delivered,
        'tx_duty_cycle': np.array([airtime_s(c) for c in configs]) / interval_s,
        'node_power_mw': 1000 * node_power_w,
    }
