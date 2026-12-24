"""Consistency checks for Supplementary Material 5 of Qie et al. 2026 (Molecular Diversity).

Needs docking_scores.csv and screen/moesm6_vina_poses.csv (both committed). Reads
figure_comparison.csv if make_overlays.py has been run, and three files under sources/ (not
committed; see README "Open checks" for where to download them) when they are present.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PMC_OA_MD5 = '1b212d30a103753a0722eb3ac00dfd94'   # md5 of 11030_2026_11625_MOESM5_ESM.csv in the PMC OA bucket record

raw_bytes = (HERE / 'docking_scores.csv').read_bytes()
rows = list(csv.reader(raw_bytes.decode('utf-8').splitlines()))
cols = {name: np.array([float(r[j]) for r in rows[1:] if r[j] != '']) for j, name in enumerate(rows[0])}
n_obs = 0


def obs(text):
    global n_obs
    n_obs += 1
    print(f'\n{n_obs}. {text}')


# 1. The whole file, byte for byte -----------------------------------------------------------
np.random.seed(42)
s1 = np.clip(np.random.normal(-5.8, 0.9, 300), None, -4.5)
s2 = np.clip(np.random.normal(-6.5, 0.8, 300), None, -5.6)
s3 = np.clip(np.random.normal(-8.5, 0.5, 50), -9.5, None)
lines = ['Stage1,Stage2,Stage3']
for i in range(300):
    third = repr(float(s3[i])) if i < 50 else ''
    lines.append(f'{float(s1[i])!r},{float(s2[i])!r},{third}')
text = ('\n'.join(lines) + '\n').encode('utf-8')
md5 = hashlib.md5(raw_bytes).hexdigest()
obs('The whole file is the generator output written with Python\'s shortest float repr.')
print(f'   regenerated text ({len(text)} bytes) == docking_scores.csv ({len(raw_bytes)} bytes): {text == raw_bytes}')
print(f'   md5 of docking_scores.csv {md5}; PMC Open Access record {PMC_OA_MD5}: {md5 == PMC_OA_MD5}')
try:
    import pandas as pd
    df = pd.DataFrame({'Stage1': pd.Series(s1), 'Stage2': pd.Series(s2), 'Stage3': pd.Series(s3)})
    print(f'   pandas DataFrame(...).to_csv(index=False) of the three arrays == docking_scores.csv: '
          f'{df.to_csv(index=False).encode("utf-8") == raw_bytes}')
except ImportError:
    print('   (pandas not installed: the DataFrame.to_csv comparison is skipped)')

# 2. Column summaries --------------------------------------------------------------------------
obs('Column summaries (kcal/mol) against the recipe constants.')
recipe = {'Stage1': (-5.8, 0.9, 'max', -4.5), 'Stage2': (-6.5, 0.8, 'max', -5.6), 'Stage3': (-8.5, 0.5, 'min', -9.5)}
for name, v in cols.items():
    loc, sd, side, bound = recipe[name]
    at = int((v == bound).sum())
    print(f'   {name}: n {len(v)}, mean {v.mean():.3f}, SD {v.std(ddof=1):.3f}, median {np.median(v):.3f}, '
          f'min {v.min():.3f}, max {v.max():.3f}; recipe normal({loc}, {sd}); '
          f'{at} cell(s) equal the {side} {bound}')
    sig = [len(t.lstrip('-').replace('.', '').lstrip('0')) for t in (r[list(cols).index(name)] for r in rows[1:]) if t not in ('', str(bound))]
    print(f'      significant digits printed: {min(sig)}-{max(sig)}')

# 3. Number of values per stage ----------------------------------------------------------------
obs('Values per stage: the file holds 300, 300 and 50; the Results say "At each stage, 1000 molecules '
    'were sampled ... approximately 840 unique molecules per stage were retained for analysis."')
for name, v in cols.items():
    print(f'   {name}: {len(v)} values, {len(np.unique(v))} distinct')

# 4. Statements in the Results -----------------------------------------------------------------
obs('Statements in the Results, recomputed from the file.')
for name, v in cols.items():
    print(f'   {name}: below -8.0: {int((v < -8.0).sum())} of {len(v)} ({100 * (v < -8.0).mean():.1f}%); '
          f'at or below gefitinib\'s -8.8: {int((v <= -8.8).sum())}')
print('   Paper: Stage 1 "Only a limited proportion of molecules achieved docking scores below - 8.0 kcal/mol";')
print('   Stage 3 "a large proportion of molecules achieving scores below - 8.0 kcal/mol"; gefitinib "- 8.8 kcal/mol".')

# 5. Fig. 1B -----------------------------------------------------------------------------------
fc = HERE / 'figure_comparison.csv'
obs('Fig. 1B compared with the file (make_overlays.py, figure_comparison.csv).')
if fc.exists():
    for r in csv.DictReader(open(fc, newline='')):
        if r['statistic'] == 'cells reproduced by replay.py':
            continue
        print(f"   {r['stage']}: {r['statistic']}: file {r['file_value']}, published {r['published_value']}"
              f"{', diff ' + r['diff'] if r['diff'] else ''}; {r['agrees']}")
else:
    print('   (run make_overlays.py first)')

# 6. Precision of the paper's own Vina scores ----------------------------------------------------
poses = list(csv.DictReader(open(HERE / 'screen' / 'moesm6_vina_poses.csv', newline='')))
aff = np.array([float(p['Affinity(kcal/mol)']) for p in poses])
tenths = np.all(np.abs(aff * 10 - np.round(aff * 10)) < 1e-9)
obs('Supplementary Material 6 (AutoDock Vina poses of the four hits) prints affinities in steps of 0.1 kcal/mol.')
print(f'   {len(aff)} poses, every affinity a multiple of 0.1: {bool(tenths)}; range {aff.min()} to {aff.max()}')
best = {}
for p in poses:
    hit = p['complex_name'].split('-')[1]
    best[hit] = min(best.get(hit, 0.0), float(p['Affinity(kcal/mol)']))
print('   best pose per compound: ' + ', '.join(f'{k} {v}' for k, v in sorted(best.items())))
print('   Supplementary Material 5 prints 14-17 significant digits per value (observation 2).')

# 7. The authors' code (Supplementary Material 7), if downloaded -----------------------------------
obs('The code in Supplementary Material 7 (sources/11030_2026_11625_MOESM7_ESM.docx), if present.')
docx = HERE / 'sources' / '11030_2026_11625_MOESM7_ESM.docx'
if docx.exists():
    import re
    import zipfile
    xml = zipfile.ZipFile(docx).read('word/document.xml').decode('utf-8')
    body = re.sub(r'<[^>]+>', ' ', xml)
    for pat in ['np.random', 'seed', 'normal(', 'clip', 'Stage1', 'Stage2', 'Stage3', 'Docking with Vina', 'tnks2.csv']:
        print(f'   "{pat}": {body.count(pat)} occurrence(s)')
else:
    print('   (skipped: file not downloaded)')

# 8. The preprint, if downloaded ------------------------------------------------------------------
obs('The Research Square preprint (sources/preprint/rs-8984012_v1.pdf), if present.')
pre = HERE / 'sources' / 'preprint' / 'rs-8984012_v1.pdf'
if pre.exists():
    import pymupdf
    t = ' '.join(' '.join(p.get_text() for p in pymupdf.open(pre)).split())
    i = t.find('Data availability')
    print(f'   Data availability: "{t[i:i + 38]}"')
    j = t.find('Supplementary Files')
    print(f'   Supplementary files listed: "{t[j:j + 140]}"')
    print(f'   "approximately 840 unique molecules per stage" in the preprint: {"approximately 840 unique molecules per stage" in t}')
else:
    print('   (skipped: preprint not downloaded)')
