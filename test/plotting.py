"""energy model plots from phy.py, board level."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

import phy as phy_model
from phy import Phy

PAYLOAD_BYTES = 30      # meshtastic: 16-byte header + 4 protobuf + 10 app bytes
PREAMBLE_SYMBOLS = 16   # meshtastic preamble
SPREADING_FACTORS = range(7, 13)
BANDWIDTHS_KHZ = (125.0, 250.0, 500.0)
TX_POWERS_DBM = (2, 5, 8, 11, 14, 17, 20, 22)

STATE_LEVELS = (
    ('Active (MCU busy)', phy_model.BOARD_ACTIVE_MA, '#555555'),
    ('Listening', phy_model.BOARD_LISTEN_MA, '#009e73'),
    ('Radio standby', phy_model.BOARD_STANDBY_MA, '#56b4e9'),
    ('Radio asleep, MCU awake', phy_model.BOARD_IDLE_MA, '#0072b2'),
    ('Light sleep', phy_model.BOARD_SLEEP_MA, '#cc79a7'),
)


def plot_energy_model(out_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for bw in BANDWIDTHS_KHZ:
        airtime_ms = [1000 * phy_model.airtime_s(Phy(sf, bw, 1, 22), PAYLOAD_BYTES, PREAMBLE_SYMBOLS)
                      for sf in SPREADING_FACTORS]
        sensitivity = [phy_model.sensitivity_dbm(sf, bw) for sf in SPREADING_FACTORS]
        axes[0, 0].plot(SPREADING_FACTORS, airtime_ms, marker='o', label=f'{int(bw)} kHz')
        axes[0, 1].plot(SPREADING_FACTORS, sensitivity, marker='o', label=f'{int(bw)} kHz')
    axes[0, 0].set(xlabel='Spreading factor', ylabel='Time on air (ms)', yscale='log',
                   title=f'Airtime, {PAYLOAD_BYTES}-byte payload, CR 4/5')
    axes[0, 1].set(xlabel='Spreading factor', ylabel='Sensitivity (dBm)',
                   title='Receiver sensitivity (noise floor + NF + required SNR)')

    axes[1, 0].plot(TX_POWERS_DBM, [phy_model.tx_current_ma(p) for p in TX_POWERS_DBM],
                    marker='o', color='#d55e00', label='Transmitting')
    for label, level, color in STATE_LEVELS:
        axes[1, 0].axhline(level, color=color, ls='--', lw=1.2, label=label)
    axes[1, 0].set(xlabel='Configured TX power (dBm)', ylabel='Board current (mA)', ylim=(0, None),
                   title=f'Measured board current by state ({phy_model.SUPPLY_VOLTAGE_V:g} V)')

    for power in (2, 8, 14, 17, 20, 22):
        energy_mj = [1000 * phy_model.tx_extra_energy_j(Phy(sf, 125.0, 1, power), PAYLOAD_BYTES, PREAMBLE_SYMBOLS)
                     for sf in SPREADING_FACTORS]
        axes[1, 1].plot(SPREADING_FACTORS, energy_mj, marker='o', label=f'{power} dBm')
    axes[1, 1].set(xlabel='Spreading factor', ylabel='TX energy above listening (mJ)', yscale='log',
                   title='Board energy per transmission, 125 kHz, CR 4/5')

    for ax in axes.flat:
        ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    print(f'saved {out_path}')
    plt.show()


if __name__ == '__main__':
    plot_energy_model(Path(__file__).parent / 'energy_model.png')
