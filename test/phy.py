import math 
import statistics
from dataclasses import dataclass
import numpy as np

# single lora radio
@dataclass(frozen=True)
class Phy:
    sf:int          # spreading factor
    bw_khz:float     # bandwdith
    cr:int          # coding rate
    tx_dbm:int      # transmit power


# --- energy model for the semtech sx1262

SUPPLY_VOLTAGE_V = 3.3
SLEEP_CURRENT_MA = 0.0012   # table 3-5 of the sx1262 datasheet
RX_CURRENT_MA = 10.1        # rx boosted mode

# table 3-6 of the sx1262 datasheet. only 14-22 are given on the datasheet,
# so, the others have to be extrapolated
# TODO: increase power after measuring the LilyGo Board
_TX_POWER_DBM = np.array([2, 5, 8, 11, 14, 17, 20, 22])
_TX_CURRENT_MA = np.array([84.5, 84.8, 85.5, 86.7, 90, 95, 102, 118])

#interpolate the powers for intermediate values
def tx_current_ma(tx_dbm: float) -> float:
    return float(np.interp(tx_dbm, _TX_POWER_DBM, _TX_CURRENT_MA))

# eq (2) in FAST
def symbol_duration_s(sf: int, bw_khz: float) -> float:
    return (2 ** sf) / (bw_khz * 1000.0)

def low_data_rate_optimize(sf: int, bw_khz: float) -> bool:
    # lora enables ldro once a symbol is longer than 16 ms (datasheet section 6.1.1.4)
    return symbol_duration_s(sf, bw_khz) > 16e-3

def airtime_s(phy: Phy, payload_bytes: int, preamble_symbols: int = 8,
              explicit_header: bool = True, crc_enabled: bool = True) -> float:
    # eq (5) in FAST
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


# --- link budget

FREQUENCY_MHZ = 915.0
PATH_LOSS_AT_REFERENCE_DB = 127.41
# FREE_SPACE_PATH_LOSS_1M_DB = 31.7 # friis equation at 915 mhz: 20*log10(4*pi*d/lambda), lamda = f/c, d=1
PATH_LOSS_EXPONENT = 2.08    # log distance model, parameter from FAST
SHADOW_SIGMA_DB =  3.57     # shadow fading standard deviation
# "Both nodes are placed in diﬀerent rooms on diﬀerent ﬂoorsof an office building. The distance between the nodes isapproximately 40 m"
# from Bors et al
REFERENCE_DISTANCE_M = 40.0
# REFERENCE_DISTANCE_M = 0 if doing the FSPL formula

# datasheet 6.1.1.1
REQUIRED_SNR_DB = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}
NOISE_FIGURE_DB = 6.0  # sx1262 rx noise figure, sx1262 datasheet

# coding rate trades airtime for a small amount of extra forward error
# correction margin. this abstracts that benefit as extra link margin
# rather than modeling bit errors directly, an approximation.
CODING_GAIN_DB = {1: 0.0, 2: 0.8, 3: 1.6, 4: 2.4}

# include thermal noise of the reciever, noise figure, and required SNR
# the paper just uses a guassian random variable for noise
def sensitivity_dbm(sf: int, bw_khz: float) -> float:
    thermal_noise_dbm = -174.0 + 10 * math.log10(bw_khz * 1000.0)
    return thermal_noise_dbm + NOISE_FIGURE_DB + REQUIRED_SNR_DB[sf]

# log distance model RSS received signal strength
# eq (7) FAST
def path_loss_db(distance_m: float) -> float:
    distance_m = max(distance_m, 1.0)
    return PATH_LOSS_AT_REFERENCE_DB + 10 * PATH_LOSS_EXPONENT * math.log10(distance_m / REFERENCE_DISTANCE_M)

def link_margin_db(distance_m: float, phy: Phy) -> float:
    recieved_dbm = phy.tx_dbm - path_loss_db(distance_m)
    return recieved_dbm - sensitivity_dbm(phy.sf, phy.bw_khz) + CODING_GAIN_DB[phy.cr]

# cumulutive distribution for a standard normal distribution
def _standard_normal_cdf(sd: float) -> float:
    return 0.5 * (1.0 + math.erf(sd / math.sqrt(2.0)))

# expected value of packet delivery
def link_pdr(distance_m: float, phy: Phy, sigma_db: float = SHADOW_SIGMA_DB) -> float:
    margin = link_margin_db(distance_m, phy)
    return _standard_normal_cdf(margin / sigma_db)

# incorporate shadow fading into the RSS calculation and determine link success
def draw_link_success(distance_m: float, phy: Phy, rng: np.random.Generator,
                       sigma_db: float = SHADOW_SIGMA_DB) -> bool:
    shadow_db = rng.normal(0.0, sigma_db)
    margin = link_margin_db(distance_m, phy) + shadow_db
    return margin > 0.0



# --- maximum range calculation

# do the inverse of the normal distrubution calculation 
def max_range_m(phy: Phy, reliability_target: float = 0.90, 
                sigma_db: float = SHADOW_SIGMA_DB) -> float:
    required_margin_db = statistics.NormalDist().inv_cdf(reliability_target) * sigma_db
    allowed_path_loss_db = (phy.tx_dbm - sensitivity_dbm(phy.sf, phy.bw_khz)
                             + CODING_GAIN_DB[phy.cr] - required_margin_db)
    exponent = (allowed_path_loss_db - PATH_LOSS_AT_REFERENCE_DB) / (10 * PATH_LOSS_EXPONENT)
    return REFERENCE_DISTANCE_M * 10 ** exponent


if __name__ == '__main__':
    best_range_phy = Phy(sf=12, bw_khz=125.0, cr=4, tx_dbm=22)
    for target in (0.50, 0.90):
        distance_km = max_range_m(best_range_phy, reliability_target=target) / 1000
        print(f'sf{best_range_phy.sf}, {int(best_range_phy.bw_khz)} khz, '
              f'cr 4/{best_range_phy.cr + 4}, {best_range_phy.tx_dbm} dbm, '
              f'{target:.0%} reliability: {distance_km:.1f} km')