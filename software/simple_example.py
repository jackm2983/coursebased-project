"""Simple example of whether relaying is worth it independent of all other simulations.
Test 1: Source to a relay. Relay transmit to the gateway with small SF.

Test 2: Source straight to gateway with large SF. Relay listening.

Compare energy consumption to determine if relaying is worth it.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import phy as phy_model
from phy import Phy

PAYLOAD_BYTES = 30          # meshtastic: 16-byte header + 4 protobuf + 10 app bytes
PREAMBLE_SYMBOLS = 16
BW_KHZ = 250.0
CR = 1
TX_DBM = 22
SPREADING_FACTORS = range(7, 13)
RELIABILITY_TARGET = 0.90
DISTANCES_M = np.linspace(100, 3000, 59)
OUT = Path(__file__).parent / 'results_relay_test'


def link(sf, distance_m):
    # per-hop delivery probability, airtime, and tx energy above listening
    config = Phy(sf=sf, bw_khz=BW_KHZ, cr=CR, tx_dbm=TX_DBM)
    pdr = phy_model.link_pdr(distance_m, config)
    airtime = phy_model.airtime_s(config, PAYLOAD_BYTES, PREAMBLE_SYMBOLS)
    energy = phy_model.tx_extra_energy_j(config, PAYLOAD_BYTES, PREAMBLE_SYMBOLS)
    return pdr, airtime, energy


def best_sf(distance_m):
    # lowest sf meeting the per-hop target, otherwise the most reliable one
    for sf in SPREADING_FACTORS:
        if link(sf, distance_m)[0] >= RELIABILITY_TARGET:
            return sf
    return max(SPREADING_FACTORS)


def direct(distance_m):
    # test 2: source to gateway in one hop, relay only listens
    sf = best_sf(distance_m)
    pdr, airtime, energy = link(sf, distance_m)
    return {'sf': sf, 'pdr': pdr, 'airtime_s': airtime,
            'energy_per_delivered_mj': 1000 * energy / pdr}


def relayed(distance_m):
    # test 2 hop: relay at the midpoint, the relay only forwards what it decoded
    hop = distance_m / 2
    sf = best_sf(hop)
    pdr, airtime, energy = link(sf, hop)
    delivered = pdr * pdr
    expected_energy = energy + pdr * energy
    expected_airtime = airtime + pdr * airtime
    return {'sf': sf, 'pdr': delivered, 'airtime_s': expected_airtime,
            'energy_per_delivered_mj': 1000 * expected_energy / delivered}


def run():
    rows = []
    for d in DISTANCES_M:
        for name, fn in (('Direct', direct), ('Relay at midpoint', relayed)):
            rows.append({'distance_m': d, 'case': name, **fn(d)})
    return pd.DataFrame(rows)


def plot(df, out_path):
    colors = {'Direct': '#0072b2', 'Relay at midpoint': '#e69f00'}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    panels = (('pdr', 'End-to-end delivery probability', 'linear'),
              ('energy_per_delivered_mj', 'TX energy above listening per delivered report (mJ)', 'log'),
              ('sf', 'Spreading factor used', 'linear'))
    for ax, (col, ylabel, yscale) in zip(axes, panels):
        for name, g in df.groupby('case'):
            ax.plot(g.distance_m / 1000, g[col], marker='o', ms=3, color=colors[name], label=name)
        ax.set(xlabel='Source distance from gateway (km)', ylabel=ylabel, yscale=yscale)
        ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=8)
    axes[0].set_ylim(0, 1.05)
    fig.suptitle(f'Direct vs one relay, {int(BW_KHZ)} kHz, CR 4/5, {TX_DBM} dBm, '
                 f'lowest SF meeting {RELIABILITY_TARGET:.0%} per hop', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    df = run()
    df.to_csv(OUT / 'relay_test.csv', index=False)
    plot(df, OUT / 'relay_test.png')
    wide = df.pivot(index='distance_m', columns='case', values='energy_per_delivered_mj')
    relay_wins = wide[wide['Relay at midpoint'] < wide['Direct']]
    print(df.round(3).to_string(index=False))
    if relay_wins.empty:
        print('relaying never uses less tx energy in this range')
    else:
        print(f'relaying uses less tx energy from {relay_wins.index.min():.0f} m')
    print(f'saved plots to {OUT}')