"""Channel load per policy and node count, as latex tables, from run_mesh.py results."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
CASES = {
    'Ideal carrier sensing': HERE / 'results_mesh_nocollisions_3hop_longfast' / 'flood_results.csv',
    'Hidden-terminal CSMA': HERE / 'results_mesh_collisions_CSMA_hiddenterminal' / 'flood_results.csv',
    'Pure ALOHA': HERE / 'results_mesh_collisions_noCSMA_purealoha' / 'flood_results.csv',
}
VARIANTS = ('Basic flooding', 'Managed flooding', 'Airtime-aware', 'Airtime-aware + ACK')
OUT = HERE / 'channel_load_table.tex'


def load_table(csv_path):
    df = pd.read_csv(csv_path)
    # channel_load is one value per topology, repeated on every node row
    per_trial = df.groupby(['variant', 'node_count', 'trial']).channel_load.first()
    return per_trial.groupby(['node_count', 'variant']).median().unstack('variant')


def to_latex(table, case):
    cols = [v for v in VARIANTS if v in table.columns]
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        rf'\caption{{Median channel load per reporting interval ({case}). '
        r'Values above 1 exceed the channel capacity.}',
        rf'\label{{tab:load_{case.split()[0].lower()}}}',
        r'\begin{tabular}{l' + 'c' * len(cols) + '}',
        r'\hline',
        'Nodes & ' + ' & '.join(cols) + r' \\',
        r'\hline',
    ]
    for node_count, row in table.iterrows():
        lines.append(f'{node_count} & ' + ' & '.join(f'{row[c]:.2f}' for c in cols) + r' \\')
    lines += [r'\hline', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    blocks = []
    for case, path in CASES.items():
        if not path.exists():
            print(f'skipping {case}, missing {path}')
            continue
        table = load_table(path)
        print(f'\n{case}\n{table.round(3).to_string()}')
        blocks.append(to_latex(table, case))
    OUT.write_text('\n'.join(blocks))
    print(f'\nsaved {OUT}')
