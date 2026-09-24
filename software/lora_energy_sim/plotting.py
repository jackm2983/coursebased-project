"""plots for the phy grounding check and the monte carlo comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import phy as phy_model
from .phy import Phy

STRATEGY_COLORS = {'star': '#0072b2', 'mesh': '#7b3294', 'flood': '#009e73'}
STRATEGY_LABELS = {'star': 'Star (direct to gateway)',
                    'mesh': 'Combined star + mesh (airtime-aware)',
                    'flood': 'Meshtastic managed flood'}


def plot_phy_grounding(settings, out):
    """airtime and sensitivity vs sf, the two quantities everything else builds on."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for bw in (125.0, 250.0, 500.0):
        airtimes = [1000 * phy_model.airtime_s(Phy(sf, bw, 1, 22), settings.payload_bytes)
                    for sf in range(7, 13)]
        sensitivities = [phy_model.sensitivity_dbm(sf, bw) for sf in range(7, 13)]
        axes[0].plot(range(7, 13), airtimes, marker='o', label=f'{int(bw)} kHz')
        axes[1].plot(range(7, 13), sensitivities, marker='o', label=f'{int(bw)} kHz')
    axes[0].set(xlabel='Spreading factor', ylabel='Packet airtime (ms)',
                title=f'Airtime, {settings.payload_bytes}-byte payload, CR 4/5')
    axes[1].set(xlabel='Spreading factor', ylabel='Sensitivity (dBm)',
                title='Receiver sensitivity (noise floor + required SNR)')
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend(title='Bandwidth')
    fig.tight_layout()
    fig.savefig(out / '01_phy_grounding.png', dpi=180)
    plt.close(fig)


def _binned_quantiles(df, x_col, y_col, bins):
    """median and interquartile range of y_col within each bin of x_col."""
    bin_labels = pd.cut(df[x_col], bins)
    grouped = df.groupby(bin_labels, observed=True)[y_col]
    stats = grouped.agg(median='median',
                         q25=lambda s: s.quantile(0.25),
                         q75=lambda s: s.quantile(0.75))
    stats['x'] = [interval.mid for interval in stats.index]
    return stats.dropna(subset=['median']).sort_values('x')


def plot_vs_distance(df, out, bins=10):
    """energy per delivered packet and delivery probability vs distance from gateway."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    edges = np.linspace(df.radius_km.min(), df.radius_km.max(), bins + 1)
    for strategy in ('star', 'mesh', 'flood'):
        stats = _binned_quantiles(df, 'radius_km', f'{strategy}_energy_mj', edges)
        color = STRATEGY_COLORS[strategy]
        axes[0].plot(stats.x, stats['median'], marker='o', color=color,
                     label=STRATEGY_LABELS[strategy])
        axes[0].fill_between(stats.x, stats.q25, stats.q75, color=color, alpha=.15)

        pdr_stats = _binned_quantiles(df, 'radius_km', f'{strategy}_pdr', edges)
        axes[1].plot(pdr_stats.x, pdr_stats['median'], marker='o', color=color)
        axes[1].fill_between(pdr_stats.x, pdr_stats.q25, pdr_stats.q75, color=color, alpha=.15)

    axes[0].set(xlabel='Distance from gateway (km)', ylabel='Energy per delivered packet (mJ)',
                yscale='log', title='Median over Monte Carlo trials, shaded band = IQR')
    axes[1].set(xlabel='Distance from gateway (km)', ylabel='Single-attempt delivery probability',
                ylim=(0, 1.05), title='Delivery probability vs distance')
    for ax in axes:
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / '02_energy_and_pdr_vs_distance.png', dpi=180)
    plt.close(fig)


def plot_vs_node_count(df, out):
    """how the comparison shifts as the same fixed area gets more densely covered.

    energy per delivered packet is only meaningful conditioned on actually
    having a route at all, so each bar is annotated with the fraction of
    nodes that were feasible. at low density a strategy can look
    artificially cheap if only its easiest cases succeeded and the rest
    dropped out as infeasible rather than being counted as a failure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    node_counts = sorted(df.node_count.unique())
    width = 0.25
    offsets = {'star': -width, 'mesh': 0.0, 'flood': width}
    for strategy in ('star', 'mesh', 'flood'):
        feasible_col = f'{strategy}_feasible' if f'{strategy}_feasible' in df.columns else None
        medians, pdrs, feasible_rates = [], [], []
        for n in node_counts:
            subset = df[df.node_count == n]
            medians.append(subset[f'{strategy}_energy_mj'].median())
            pdrs.append(subset[f'{strategy}_pdr'].median())
            feasible_rates.append(subset[feasible_col].mean() if feasible_col else 1.0)
        x = np.arange(len(node_counts)) + offsets[strategy]
        bars = axes[0].bar(x, medians, width=width, color=STRATEGY_COLORS[strategy],
                            label=STRATEGY_LABELS[strategy])
        for bar, rate in zip(bars, feasible_rates):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                         f'{rate:.0%}', ha='center', va='bottom', fontsize=7)
        axes[1].bar(x, pdrs, width=width, color=STRATEGY_COLORS[strategy])
        axes[2].bar(x, feasible_rates, width=width, color=STRATEGY_COLORS[strategy])
    for ax in axes:
        ax.set_xticks(np.arange(len(node_counts)))
        ax.set_xticklabels(node_counts)
        ax.set_xlabel('Nodes covering the same fixed area')
        ax.grid(axis='y', alpha=.3)
    axes[0].set(ylabel='Median energy per delivered packet (mJ)', yscale='log',
                title='Energy given a route exists\n(label = fraction of nodes with one)')
    axes[1].set(ylabel='Median single-attempt delivery probability', ylim=(0, 1.05),
                title='Delivery probability vs network density')
    axes[2].set(ylabel='Fraction of nodes with any feasible route', ylim=(0, 1.05),
                title='Reachability vs network density')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / '03_energy_and_pdr_vs_node_count.png', dpi=180)
    plt.close(fig)
