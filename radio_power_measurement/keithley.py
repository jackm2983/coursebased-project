
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
from pathlib import Path

file_path = Path(__file__).resolve().parent / "lorawan_power.csv"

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

energy = np.trapezoid(power, time)

print(f"Samples:          {len(df):,}")
print(f"Duration:         {time[-1] - time[0]:.3f} s")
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

axes[0].plot(time, power * 1000, linewidth=0.7)
axes[0].set_ylabel("Power (mW)")
axes[0].set_title("Power Consumption")

axes[1].plot(time, current * 1000, linewidth=0.7)
axes[1].set_ylabel("Current (mA)")
axes[1].set_title("Supply Current")

axes[2].plot(time, voltage, linewidth=0.7)
axes[2].set_ylabel("Voltage (V)")
axes[2].set_xlabel("Time (s)")
axes[2].set_title("Supply Voltage")

for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.margins(x=0)

def on_key(event):
    if event.key == "r":
        for ax in axes:
            ax.relim()
            ax.autoscale()
        fig.canvas.draw_idle()

fig.canvas.mpl_connect("key_press_event", on_key)

# plt.savefig(
#     file_path.parent / "lilygo_continuous_recieve.png",
#     dpi=300
# )

plt.show()
