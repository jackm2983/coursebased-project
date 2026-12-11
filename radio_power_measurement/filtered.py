
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
from pathlib import Path

file_path = Path(__file__).resolve().parent / "continuous_receive.csv"

enable_filter = True
cutoff_frequency = 1.0
show_raw_data = True

df = pd.read_csv(file_path, skiprows=8, encoding="utf-8-sig")

for column in ["Reading", "Value", "Relative Time"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=["Reading", "Value", "Relative Time"])
df = df.sort_values("Relative Time")

time = df["Relative Time"].to_numpy()
power = df["Reading"].to_numpy()
voltage = df["Value"].to_numpy()

current = np.divide(
    power,
    voltage,
    out=np.full_like(power, np.nan),
    where=np.abs(voltage) > 1e-9
)

sample_interval = np.median(np.diff(time))
sample_rate = 1 / sample_interval

def low_pass_filter(data, cutoff, fs):
    if cutoff <= 0:
        raise ValueError("Cutoff frequency must be positive")

    window_size = max(1, round(0.443 * fs / cutoff))
    window_size = min(window_size, len(data))

    if window_size % 2 == 0 and window_size > 1:
        window_size -= 1

    kernel = np.ones(window_size) / window_size
    padding = window_size // 2
    padded = np.pad(data, padding, mode="edge")

    return np.convolve(padded, kernel, mode="valid")

if enable_filter:
    filtered_power = low_pass_filter(power, cutoff_frequency, sample_rate)
    filtered_voltage = low_pass_filter(voltage, cutoff_frequency, sample_rate)
    filtered_current = low_pass_filter(current, cutoff_frequency, sample_rate)
else:
    filtered_power = power
    filtered_voltage = voltage
    filtered_current = current

energy = np.trapezoid(power, time)

print(f"Samples:          {len(df):,}")
print(f"Duration:         {time[-1] - time[0]:.3f} s")
print(f"Sampling rate:    {sample_rate:.2f} Hz")
print(f"Average power:    {np.mean(power) * 1000:.3f} mW")
print(f"Peak power:       {np.max(power) * 1000:.3f} mW")
print(f"Average current:  {np.nanmean(current) * 1000:.3f} mA")
print(f"Peak current:     {np.nanmax(current) * 1000:.3f} mA")
print(f"Minimum voltage:  {np.min(voltage):.3f} V")
print(f"Total energy:     {energy:.6f} J")

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 9),
    sharex=True,
    constrained_layout=True
)

fig.suptitle("LilyGO Power Analysis - Keithley 2450", fontsize=15)

signals = [
    (
        power * 1000,
        filtered_power * 1000,
        "Power (mW)",
        "Power Consumption"
    ),
    (
        current * 1000,
        filtered_current * 1000,
        "Current (mA)",
        "Supply Current"
    ),
    (
        voltage,
        filtered_voltage,
        "Voltage (V)",
        "Supply Voltage"
    )
]

for ax, (raw, filtered, ylabel, title) in zip(axes, signals):

    if enable_filter and show_raw_data:
        ax.plot(
            time,
            raw,
            linewidth=0.5,
            alpha=0.25,
            label="Raw"
        )

    ax.plot(
        time,
        filtered,
        linewidth=1.2,
        label="Filtered" if enable_filter else "Raw"
    )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.margins(x=0)

    if enable_filter and show_raw_data:
        ax.legend()

axes[2].set_xlabel("Time (s)")

def on_key(event):
    if event.key == "r":
        for ax in axes:
            ax.relim()
            ax.autoscale()
        fig.canvas.draw_idle()

fig.canvas.mpl_connect("key_press_event", on_key)

plt.savefig(
    file_path.parent / "lilygo_continuous_receive_filtered.png",
    dpi=300
)

plt.show()
