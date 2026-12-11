"""Latex table comparing radio presets and hop limits at one node count."""

from pathlib import Path

import pandas as pd

NODE_COUNT = 60
HERE = Path(__file__).parent

# folder, preset label, hop limit
RUNS = (
    ('results_mesh_nocollisions_3hop_longfast', 'LONG\\_FAST', 3),
    ('results_mesh_nocollisions_6hop_longfast', 'LONG\\_FAST', 6),
    ('results_mesh_nocollisions_6hop_mediumfast', 'MEDIUM\\_FAST', 6),
    ('results_mesh_nocollisions_3hop_longslow', 'LONG\\_SLOW', 3),
)
VARIANTS = ('Basic flooding', 'Managed flooding', 'Airtime-aware', 'Airtime-aware + ACK')


def summarize(folder):
    # same per-trial metrics as the node-count plots, then the median over trials
    df = pd.read_csv(HERE / folder / 'flood_results.csv')
    df = df[df.node_count == NODE_COUNT]
    per_trial = df.groupby(['variant', 'trial']).agg(
        pdr=('pdr', 'mean'), energy=('energy_mj', 'sum'), delivered=('pdr', 'sum'),
        airtime=('airtime_s', 'mean')).reset_index()
    per_trial['energy_per_delivered'] = per_trial.energy / per_trial.delivered
    return per_trial.groupby('variant')[['pdr', 'energy_per_delivered', 'airtime']].median()


def latex_table():
    lines = [
        '\\begin{table}[htbp]',
        '\\centering',
        f'\\caption{{Mesh policy performance by radio preset and hop limit at {NODE_COUNT} nodes, '
        'without collisions. LONG\\_FAST is SF11 at 250 kHz, MEDIUM\\_FAST is SF9 at 250 kHz, and LONG\\_SLOW is SF12 at 125 kHz. '
        'Energy is transmit energy above listening per delivered report, and airtime is per generated report. '
        'Values are medians over trials.}',
        '\\label{tab:preset_comparison}',
        '\\begin{tabular}{llrrr}',
        '\\toprule',
        'Preset & Policy & Delivery & Energy (mJ) & Airtime (s) \\\\',
        '\\midrule',
    ]
    for i, (folder, preset, hops) in enumerate(RUNS):
        stats = summarize(folder)
        for j, variant in enumerate(VARIANTS):
            label = f'{preset}, {hops} hops' if j == 0 else ''
            row = stats.loc[variant]
            lines.append(f'{label} & {variant} & {row.pdr:.2f} & '
                         f'{row.energy_per_delivered:.0f} & {row.airtime:.2f} \\\\')
        if i < len(RUNS) - 1:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(lines)


if __name__ == '__main__':
    table = latex_table()
    (HERE / 'preset_table.tex').write_text(table + '\n')
    print(table)
