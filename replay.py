"""Regenerate Supplementary Material 5 (11030_2026_11625_MOESM5_ESM.csv) of Qie et al. 2026,
Molecular Diversity, and compare every cell with the published file.

docking_scores.csv is a copy of the published file: columns Stage1 (300 values), Stage2 (300)
and Stage3 (50). Recipe: NumPy's legacy generator, np.random.seed(42), then three
np.random.normal() calls in column order, each held at one bound with np.clip():

    Stage1 = clip(normal(-5.8, 0.9, 300), upper -4.5)    draws   0-299
    Stage2 = clip(normal(-6.5, 0.8, 300), upper -5.6)    draws 300-599
    Stage3 = clip(normal(-8.5, 0.5,  50), lower -9.5)    draws 600-649

A cell counts as reproduced only when the published number equals the generated float exactly.
Writes compare.csv and exits non-zero on any mismatch.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the recipe ------------------------------------------------------------------------
np.random.seed(42)
draws = {
    'Stage1': np.random.normal(-5.8, 0.9, 300),   # stream positions 0-299
    'Stage2': np.random.normal(-6.5, 0.8, 300),   # stream positions 300-599
    'Stage3': np.random.normal(-8.5, 0.5, 50),    # stream positions 600-649
}
first_position = {'Stage1': 0, 'Stage2': 300, 'Stage3': 600}
generated = {
    'Stage1': np.clip(draws['Stage1'], None, -4.5),   # values above -4.5 printed as -4.5
    'Stage2': np.clip(draws['Stage2'], None, -5.6),   # values above -5.6 printed as -5.6
    'Stage3': np.clip(draws['Stage3'], -9.5, None),   # values below -9.5 printed as -9.5
}

# --- the published file ------------------------------------------------------------------
with open(HERE / 'docking_scores.csv', newline='', encoding='utf-8') as f:
    rows = list(csv.reader(f))
header, body = rows[0], rows[1:]

out = []
tally = {}
for col_index, name in enumerate(header):
    ok = n = capped = 0
    for i, row in enumerate(body):
        text = row[col_index]
        if text == '':
            continue                               # Stage3 has 50 values; rows 51-300 are blank
        published = float(text)
        gen = float(generated[name][i]) if i < len(generated[name]) else None
        is_capped = gen is not None and gen != float(draws[name][i])
        same = gen is not None and published == gen
        n += 1
        ok += same
        capped += same and is_capped
        d = None if gen is None else published - gen
        out.append({
            'csv_line': i + 2,                     # line in the file (line 1 is the header)
            'column': name,
            'stream_position': first_position[name] + i,
            'held_at_bound': 'yes' if is_capped else 'no',
            'published': text,
            'generated': '' if gen is None else repr(gen),
            'diff': '' if d is None else ('0' if d == 0 else f'{d:.2e}'),
        })
    tally[name] = (ok, n, capped)

with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print('Supplementary Material 5 (docking_scores.csv), np.random.seed(42), np.random.normal + np.clip')
total_ok = total_n = 0
for name, (ok, n, capped) in tally.items():
    print(f'{name}: {ok} of {n} cells equal the generated value exactly ({capped} of them held at the bound)')
    total_ok += ok
    total_n += n
print(f'\n{total_ok} of {total_n} cells reproduced exactly.')
sys.exit(0 if total_ok == total_n else 1)
