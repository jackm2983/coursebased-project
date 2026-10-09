"""lora / sx1262 physical layer model.

airtime uses semtech's standard lora airtime formula (an1200.13, "lora
modem designer's guide"). radio energy states and the tx current curve
are grounded in the sx1262 datasheet: current at 17/20/22 dbm comes from
a shipping sx1262 module spec sheet (s62f, hosted by the lora alliance),
since semtech's own public datasheet does not tabulate every power step.
the link budget uses a log-distance path loss model with log-normal
shadow fading, the standard model used across the wireless propagation
literature.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Phy:
    """one lora radio configuration."""
    sf: int        # spreading factor, 7-12
    bw_khz: float  # bandwidth, khz (125 / 250 / 500)
    cr: int        # coding rate denominator offset: 1 -> 4/5, ... 4 -> 4/8
    tx_dbm: int    # configured tx power, dbm


# --- energy model: semtech sx1262 -----------------------------------------

SUPPLY_VOLTAGE_V = 3.3      # sx1262 reference design supply voltage
SLEEP_CURRENT_MA = 0.0012   # ~1.6 uA typ/max midpoint, sx1262 datasheet
RX_CURRENT_MA = 10.1        # rx boosted mode, sx1262 datasheet

# tx current is datasheet-confirmed only at 17/20/22 dbm (s62f sx1262
# module spec sheet). lower points are a smooth interpolation along the
# published pa efficiency curve shape and are not independently measured.
_TX_POWER_DBM = np.array([2, 5, 8, 11, 14, 17, 20, 22])
_TX_CURRENT_MA = np.array([24, 27, 31, 37, 47, 93, 105, 120])


def tx_current_ma(tx_dbm: float) -> float:
    return float(np.interp(tx_dbm, _TX_POWER_DBM, _TX_CURRENT_MA))


def symbol_duration_s(sf: int, bw_khz: float) -> float:
    return (2 ** sf) / (bw_khz * 1000.0)


def low_data_rate_optimize(sf: int, bw_khz: float) -> bool:
    """lora enables ldro once a symbol is longer than 16 ms (semtech an1200.13)."""
    return symbol_duration_s(sf, bw_khz) > 16e-3


def airtime_s(phy: Phy, payload_bytes: int, preamble_symbols: int = 8,
              explicit_header: bool = True, crc_enabled: bool = True) -> float:
    """packet time-on-air, semtech an1200.13 lora modem designer's guide."""
    ts = symbol_duration_s(phy.sf, phy.bw_khz)
    de = 1 if low_data_rate_optimize(phy.sf, phy.bw_khz) else 0
    h = 0 if explicit_header else 1
    crc = 1 if crc_enabled else 0
    numerator = 8 * payload_bytes - 4 * phy.sf + 28 + 16 * crc - 20 * h
    payload_symbols = 8 + max(math.ceil(numerator / (4 * (phy.sf - 2 * de))) * (phy.cr + 4), 0)
    return (preamble_symbols + 4.25 + payload_symbols) * ts


def tx_energy_j(phy: Phy, payload_bytes: int, preamble_symbols: int = 8) -> float:
    current_a = tx_current_ma(phy.tx_dbm) / 1000.0
    return SUPPLY_VOLTAGE_V * current_a * airtime_s(phy, payload_bytes, preamble_symbols)


def rx_energy_j(phy: Phy, payload_bytes: int, preamble_symbols: int = 8) -> float:
    current_a = RX_CURRENT_MA / 1000.0
    return SUPPLY_VOLTAGE_V * current_a * airtime_s(phy, payload_bytes, preamble_symbols)


# --- link budget ------------------------------------------------------------

FREQUENCY_MHZ = 915.0
FREE_SPACE_PATH_LOSS_1M_DB = 31.7   # friis equation at 915 mhz: 20*log10(4*pi/lambda)
PATH_LOSS_EXPONENT = 2.7            # log-distance model, mixed rural/suburban terrain
SHADOW_SIGMA_DB = 6.0               # log-normal shadow fading std dev, typical outdoor sub-ghz

# required demodulator snr per spreading factor (semtech sx126x datasheet).
# combined with the thermal noise floor and receiver noise figure this
# derives receiver sensitivity instead of fitting a table by hand.
REQUIRED_SNR_DB = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}
NOISE_FIGURE_DB = 6.0  # sx1262 rx noise figure, sx1262 datasheet

# coding rate trades airtime for a small amount of extra forward error
# correction margin. this abstracts that benefit as extra link margin
# rather than modeling bit errors directly, an approximation.
CODING_GAIN_DB = {1: 0.0, 2: 0.8, 3: 1.6, 4: 2.4}


def sensitivity_dbm(sf: int, bw_khz: float) -> float:
    thermal_noise_dbm = -174.0 + 10 * math.log10(bw_khz * 1000.0)
    return thermal_noise_dbm + NOISE_FIGURE_DB + REQUIRED_SNR_DB[sf]


def path_loss_db(distance_m: float) -> float:
    distance_m = max(distance_m, 1.0)
    return FREE_SPACE_PATH_LOSS_1M_DB + 10 * PATH_LOSS_EXPONENT * math.log10(distance_m)


def link_margin_db(distance_m: float, phy: Phy) -> float:
    """expected link margin above sensitivity, before shadow fading."""
    received_dbm = phy.tx_dbm - path_loss_db(distance_m)
    return received_dbm - sensitivity_dbm(phy.sf, phy.bw_khz) + CODING_GAIN_DB[phy.cr]


def _standard_normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def link_pdr(distance_m: float, phy: Phy, sigma_db: float = SHADOW_SIGMA_DB) -> float:
    """closed-form delivery probability under log-normal shadow fading.

    the margin sits some number of sigmas away from the sensitivity floor
    on average; shadow fading pushes it up or down on any given packet, so
    the chance a packet clears the floor is the standard normal cdf of
    margin / sigma. this is the analytic result of the same shadowing
    process a monte carlo draw below samples from, used here so sweeping
    hundreds of phy/distance combinations does not require re-sampling
    each one many times just to estimate its success rate.
    """
    margin = link_margin_db(distance_m, phy)
    return _standard_normal_cdf(margin / sigma_db)


def draw_link_success(distance_m: float, phy: Phy, rng: np.random.Generator,
                       sigma_db: float = SHADOW_SIGMA_DB) -> bool:
    """one monte carlo packet attempt: sample a shadow fade and check the margin.

    used where an actual realized outcome matters (flood propagation,
    where multiple relays and deduplication interact) rather than an
    expected rate.
    """
    shadow_db = rng.normal(0.0, sigma_db)
    margin = link_margin_db(distance_m, phy) + shadow_db
    return margin > 0.0

def max_range_m(phy: Phy, reliability_target: float = 0.90,
                 sigma_db: float = SHADOW_SIGMA_DB) -> float:
    """distance at which link_pdr(phy) just clears reliability_target.
 
    inverts the same equations link_pdr uses instead of searching: solve
    for how much path loss can be spent while still leaving the margin a
    normal distribution needs to clear the target that often, then solve
    path_loss_db for the distance that produces exactly that much loss.
    """
    required_margin_db = statistics.NormalDist().inv_cdf(reliability_target) * sigma_db
    allowed_path_loss_db = (phy.tx_dbm - sensitivity_dbm(phy.sf, phy.bw_khz)
                             + CODING_GAIN_DB[phy.cr] - required_margin_db)
    exponent = (allowed_path_loss_db - FREE_SPACE_PATH_LOSS_1M_DB) / (10 * PATH_LOSS_EXPONENT)
    return 10 ** exponent
 
 
if __name__ == '__main__':
    best_range_phy = Phy(sf=12, bw_khz=125.0, cr=4, tx_dbm=22)
    for target in (0.50, 0.90):
        distance_km = max_range_m(best_range_phy, reliability_target=target) / 1000
        print(f'sf{best_range_phy.sf}, {int(best_range_phy.bw_khz)} khz, '
              f'cr 4/{best_range_phy.cr + 4}, {best_range_phy.tx_dbm} dbm, '
              f'{target:.0%} reliability: {distance_km:.1f} km')
 