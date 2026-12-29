# Reproducing data in "Integrating machine learning-based molecular design with experimental validation for the discovery of EGFR inhibitors in lung cancer" with a random number generator

**Summary**

- All **650 values** of Supplementary Material 5 (`11030_2026_11625_MOESM5_ESM.csv`, columns `Stage1`, `Stage2`, `Stage3`) equal the output of NumPy's legacy generator seeded with `np.random.seed(42)`: three `np.random.normal()` calls in column order (draws 0–649), each held at one bound with `np.clip()`.
- The program's output, written as CSV, is **byte-for-byte identical** to the published file (same MD5 as the PMC Open Access copy).
- The columns are labelled by reinforcement-learning stage and are the docking scores drawn in Fig. 1B ("Comparison of docking score distributions across reinforcement learning stages"). Fig. 1B's nine median and quartile lines lie within 0.03 kcal/mol of the file's values, and the violin outlines follow a kernel density of the file's values (r = 0.988–0.993).
- The paper describes these scores as AutoDock Vina results for molecules sampled at each stage; it does not say any values were simulated. The file has 300, 300 and 50 values, where the Results report "approximately 840 unique molecules per stage".

## Paper

Hailing Qie, Liyuan Wang, Ce Li, Chen Wu, Yong Wang, Kuo Xiao, Lili Diao. "Integrating machine learning-based molecular design with experimental validation for the discovery of EGFR inhibitors in lung cancer." *Molecular Diversity* 2026; 30(6): 9635–9651, published 15 June 2026.
[doi:10.1007/s11030-026-11625-z](https://doi.org/10.1007/s11030-026-11625-z) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC13736311).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Open the article at https://doi.org/10.1007/s11030-026-11625-z and download "Supplementary Material 5" (`11030_2026_11625_MOESM5_ESM.csv`) from its Supplementary Information section; the same file is in the PMC Open Access copy, PMC13736311. It has a header line `Stage1,Stage2,Stage3` and 300 data lines: `Stage1` and `Stage2` fill lines 2–301, `Stage3` fills lines 2–51 and is blank below. `docking_scores.csv` in this repository is an unmodified copy of that file, so you can compare the two directly.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Molecular-Diversity-2026-PMC13736311-10.1007--s11030-026-11625-z-docking-score-distributions.git
   cd Molecular-Diversity-2026-PMC13736311-10.1007--s11030-026-11625-z-docking-score-distributions
   ```
3. **Install.** You need Python 3. Then run:
   ```
   pip install -r requirements.txt
   ```
   The replay uses NumPy's legacy `RandomState` (`np.random.seed`, `np.random.normal`), whose stream has not changed between NumPy versions.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   Supplementary Material 5 (docking_scores.csv), np.random.seed(42), np.random.normal + np.clip
   Stage1: 300 of 300 cells equal the generated value exactly (23 of them held at the bound)
   Stage2: 300 of 300 cells equal the generated value exactly (37 of them held at the bound)
   Stage3: 50 of 50 cells equal the generated value exactly (1 of them held at the bound)

   650 of 650 cells reproduced exactly.
   ```
   Success means the last line reads `650 of 650 cells reproduced exactly.` and the exit status is 0. It also writes `compare.csv`, with the published value, the generated value and their difference for every cell.
5. **Check it by hand, without this repository's code.** Paste this into a Python session that has NumPy:
   ```python
   import numpy as np
   np.random.seed(42)
   stage1 = np.random.normal(-5.8, 0.9, 300)
   for v in stage1[:4]:
       print(repr(float(v)))
   stage2 = np.random.normal(-6.5, 0.8, 300)
   print(repr(float(stage2[0])))
   ```
   It prints:
   ```
   -5.35295726228989
   -5.924437871054066
   -5.217080315709376
   -4.429273129232777
   -7.163196008737658
   ```
   | printed | published cell |
   |---|---|
   | -5.35295726228989 | `Stage1`, line 2: `-5.35295726228989` |
   | -5.924437871054066 | `Stage1`, line 3: `-5.924437871054066` |
   | -5.217080315709376 | `Stage1`, line 4: `-5.217080315709376` |
   | -4.429273129232777 | `Stage1`, line 5: `-4.5` (above the bound −4.5, so held at it) |
   | -7.163196008737658 | `Stage2`, line 2: `-7.163196008737658` |

## Dataset

Supplementary Material 5 has no caption beyond its name. Its three columns are named after the three reinforcement-learning (RL) stages, and they hold the values plotted in Fig. 1B (see the comparison below).

- Fig. 1 caption: "Monitoring generative model performance during transfer learning and reinforcement learning. A NLL evolution over training epochs. B Comparison of docking score distributions across reinforcement learning stages".
- Results, "Stage-wise reinforcement learning drives directed structural convergence": "At each stage, 1000 molecules were sampled for statistical evaluation. After removal of invalid and duplicate structures, approximately 840 unique molecules per stage were retained for analysis. In the first stage, docking scores displayed a broad distribution centered around moderate binding energies." Later: "For reference, gefitinib yielded a docking score of − 8.8 kcal/mol under identical parameters, and several generated molecules approached this benchmark (Fig. 1 B)."
- Methods: "Docking scores calculated by AutoDock Vina were directly incorporated into the reward function." and "DockStream provides an automated docking interface compatible with multiple docking engines; AutoDock Vina was employed as the underlying docking engine in this study."
- Data availability: "The datasets generated and analyzed during the current study are included in this published article and its supplementary information files."
- The only random step the paper describes is the dataset split: "The dataset was randomly divided into training and validation subsets using a fixed random seed to ensure reproducibility." (Data collection and cleaning). No sentence calls the docking scores simulated, synthetic, illustrative or random.

## Finding

The complete program, in the order of the draws:

```python
import numpy as np

np.random.seed(42)                                   # one seed for the whole file

stage1 = np.random.normal(-5.8, 0.9, 300)            # column Stage1: draws 0-299
stage1 = np.clip(stage1, None, -4.5)                 # values above -4.5 are written as -4.5

stage2 = np.random.normal(-6.5, 0.8, 300)            # column Stage2: draws 300-599
stage2 = np.clip(stage2, None, -5.6)                 # values above -5.6 are written as -5.6

stage3 = np.random.normal(-8.5, 0.5, 50)             # column Stage3: draws 600-649
stage3 = np.clip(stage3, -9.5, None)                 # values below -9.5 are written as -9.5

# write the file: 300 data lines; Stage3 is blank after line 51
with open("11030_2026_11625_MOESM5_ESM.csv", "w") as f:
    f.write("Stage1,Stage2,Stage3\n")
    for i in range(300):
        third = repr(float(stage3[i])) if i < 50 else ""
        f.write(f"{float(stage1[i])!r},{float(stage2[i])!r},{third}\n")
```

- **Distributions.** `Stage1` is normal with mean −5.8 and SD 0.9, `Stage2` mean −6.5 and SD 0.8, `Stage3` mean −8.5 and SD 0.5 (kcal/mol).
- **Bounds.** 23 `Stage1` cells are exactly −4.5 and 37 `Stage2` cells exactly −5.6, where the draw was higher; one `Stage3` cell is exactly −9.5, where the draw was −9.848. These 61 cells are the ones the screen left unclaimed.
- **Stream positions.** The three columns are consecutive pieces of one stream, draws 0–649, in column order, so one program seeded once drew them.
- **Storage.** Every value is written as Python's shortest round-trip `repr` (14–17 significant digits). The program above, or `pandas.DataFrame(...).to_csv(index=False)` of the three arrays, writes a file byte-identical to the published one (observation 1).
- The paper does not say that these values were simulated.

"How to reproduce" above shows how to run it and check it.

## Published vs generated values

First three lines, the first line held at a bound, and the last line of each column. `compare.csv` has all 650 cells.

| column | file line | draw | published | generated | held at bound |
|---|---|---|---|---|---|
| Stage1 | 2 | 0 | -5.35295726228989 | -5.35295726228989 | no |
| Stage1 | 3 | 1 | -5.924437871054066 | -5.924437871054066 | no |
| Stage1 | 4 | 2 | -5.217080315709376 | -5.217080315709376 | no |
| Stage1 | 5 | 3 | -4.5 | -4.5 | yes |
| Stage1 | 301 | 299 | -5.233334042268749 | -5.233334042268749 | no |
| Stage2 | 2 | 300 | -7.163196008737658 | -7.163196008737658 | no |
| Stage2 | 3 | 301 | -6.948144832157576 | -6.948144832157576 | no |
| Stage2 | 4 | 302 | -5.902165115901391 | -5.902165115901391 | no |
| Stage2 | 8 | 306 | -5.6 | -5.6 | yes |
| Stage2 | 301 | 599 | -6.198159605564118 | -6.198159605564118 | no |
| Stage3 | 2 | 600 | -8.121505691677324 | -8.121505691677324 | no |
| Stage3 | 3 | 601 | -8.961082662088813 | -8.961082662088813 | no |
| Stage3 | 4 | 602 | -8.06519703994717 | -8.06519703994717 | no |
| Stage3 | 48 | 646 | -9.5 | -9.5 | yes |
| Stage3 | 51 | 649 | -8.151896817593292 | -8.151896817593292 | no |

## Figure 1B compared with Supplementary Material 5

Fig. 1B is a raster image in the article PDF: one violin per stage, a dashed median line and two dotted quartile lines. `make_overlays.py` calibrates the y axis on the panel's ticks −4 and −10 (1 pixel row = 0.012 kcal/mol), measures the nine lines and the violin outlines, and compares them with the file (`figure_comparison.csv`, `figure_points.csv`).

| stage | file values | median, file / published | quartiles, file / published | outline vs kernel density of the file |
|---|---|---|---|---|
| Stage1 | 300 (all reproduced) | −5.747 / −5.745 | −6.415, −5.236 / −6.421, −5.232 | r = 0.9930 |
| Stage2 | 300 (all reproduced) | −6.515 / −6.513 | −7.064, −6.007 / −7.076, −6.004 | r = 0.9881 |
| Stage3 | 50 (all reproduced) | −8.500 / −8.498 | −8.893, −8.125 / −8.916, −8.114 | r = 0.9922 |

- **All three violins plot the file's values.** The nine lines agree within 0.03 kcal/mol (largest difference 0.023, Stage3 first quartile). The outline widths follow a Gaussian kernel density of the file's values with Scott's bandwidth (correlation 0.988–0.993 over every pixel row of each violin).
- **The outlines extend past the file's extremes** by 0.43–0.50 kcal/mol at both ends (Stage1 −4.000 to −9.219 against file −4.5 to −8.717; Stage2 −5.165 to −8.905 against −5.6 to −8.477; Stage3 −6.808 to −9.965 against −7.277 to −9.5). This is about two kernel bandwidths (0.44–0.52), the default extension of a kernel-density violin that is not cut at the data.
- **The plotted outlines follow the values held at the bounds,** not the draws before them: the draws before the bounds reach −2.33 (Stage1) and −4.04 (Stage2), and their density outline (grey dashed in the image) sits outside the published outline at the top of both violins.

The article's licence (CC BY-NC-ND 4.0) does not allow sharing adapted material, so the overlay on the published panel stays in the local `sources/` folder. The image below replots the file's values on the panel's axis with the marks measured from the published panel; it contains no part of the published image.

## Figure overlays

Red: the file's values (every one reproduced by `replay.py`), their kernel density and their median and quartiles; black: outline points and median and quartile lines measured on the published Fig. 1B; grey dashed: density of the draws before the bounds.

![Fig. 1B: published marks, and the Supplementary Material 5 values replotted](overlays/figure_1b_replot.png)

Fig. 1B of Qie et al. 2026 (CC BY-NC-ND 4.0), measured; replotted with the Supplementary Material 5 values, no published pixels reproduced.

## Supporting observations (`python checks.py`)

1. **The file is the program's output, byte for byte.** The regenerated text (11,765 bytes) equals `docking_scores.csv`, whose MD5 (`1b212d30a103753a0722eb3ac00dfd94`) equals the PMC Open Access record of `11030_2026_11625_MOESM5_ESM.csv`.
2. **The column means sit on the round centres.** Means −5.839, −6.566 and −8.477 kcal/mol, medians −5.747, −6.515 and −8.500, against the recipe centres −5.8, −6.5 and −8.5.
3. **The number of values per stage differs from the text.** The file holds 300, 300 and 50 values; the Results say "1000 molecules were sampled" per stage and "approximately 840 unique molecules per stage were retained for analysis". `Stage1` has 278 distinct values and `Stage2` 264, because of the repeated bound values.
4. **The Results' qualitative statements agree with the file.** The Results give no counts; they describe a "limited proportion" below −8.0 kcal/mol in Stage 1 and a "large proportion" in Stage 3, and for Stage 2 say only that "the proportion of high-affinity candidates increased". Below −8.0 kcal/mol: 2 of 300 in Stage1 (0.7%), 7 of 300 in Stage2, 40 of 50 in Stage3 (80%). At or below gefitinib's −8.8: 14 Stage3 values, none in Stages 1–2.
5. **Fig. 1B plots the file's values** (section above): nine median and quartile lines within 0.03 kcal/mol, outline correlation 0.988–0.993 with the file's kernel density.
6. **Precision.** The paper's own Vina results for the four hits (Supplementary Material 6, `screen/moesm6_vina_poses.csv`, 80 poses) are all multiples of 0.1 kcal/mol (best poses: Hit1 −7.8, Hit2 −7.7, Hit3 −7.7, Hit4 −8.7). Supplementary Material 5 prints 14–17 significant digits.
7. **The authors' code (Supplementary Material 7) does not make the file.** Its notebook and REINVENT4 configuration contain no `np.random`, `seed`, `normal(` or `clip`, and no `Stage1`–`Stage3` column; it configures a "Docking with Vina" component and reads `notebooks/data/tnks2.csv`.
8. **The preprint has no data file** (see "Earlier version").

Peer review: Springer publishes no review reports for this article (none found at https://link.springer.com/article/10.1007/s11030-026-11625-z/peer-review).

## Earlier version

A preprint of the same manuscript was posted on Research Square on 20 March 2026 ([doi:10.21203/rs.3.rs-8984012/v1](https://doi.org/10.21203/rs.3.rs-8984012/v1)), after submission (received 27 February 2026) and before acceptance (12 June 2026).

- Its Fig. 1 shows the same two panels (compared by eye, not measured).
- Its Data availability statement reads "Not Applicable", and its supplementary files are `preds.xlsx` (identical to Supplementary Material 1) and `Supportinginformation.docx`. Supplementary Material 5 is not among them, so the CSV was added between the preprint and publication, together with the published statement that the datasets "are included in this published article and its supplementary information files" (observation 8 of `checks.py`, when the preprint is in `sources/`).

## Not explained

- Nothing in the file is unreproduced: all 650 cells equal the generator's output.
- Where the other bounds would be is not determined: any lower bound for `Stage1` and `Stage2` at or below their minimum draws (−8.717, −8.477), and any upper bound for `Stage3` at or above −7.277, gives the same file.
- How Fig. 1A's NLL curves were obtained is not examined; their values are not in any supplementary file.

## Open checks

- The other numeric supplements were not fully screened. Supplementary Material 3 (cell viability, 11 doses × 5 compounds × 3 replicates): every column falls monotonically with dose, so `rngdetect screen` tests none of them (`screen/moesm3_<compound>/`, 0 sequences); a screen of the whole sheet (`screen/moesm3_viability/`), which reads its 11 rows as sequences, stopped at the CPU screen's 600 s limit with no hit. Supplementary Material 6 (80 Vina poses): the screen of its two testable columns stopped at the same limit with no hit (`screen/moesm6/`). Supplementary Materials 1/2 (identical ADMET predictions, 4 rows) and 4 (MM-PBSA, 4 rows) are too short to screen.
- The panel's plotting software is not identified; the violin extension of about two bandwidths matches a kernel density that is not cut at the data's extremes (for example seaborn's default `cut=2`).
- The supplementary files can be downloaded from the article page or PMC13736311 into `sources/` to run observations 7 and 8 and `make_overlays.py`; the preprint PDF is at https://www.researchsquare.com/article/rs-8984012/v1.pdf.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-spreadsheet screen, 2026-12-24).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- `np.random.normal` in the legacy `RandomState` uses the polar (Marsaglia) method and caches the second value of each pair; 650 normal values use 325 pairs, so the three calls fall on even stream positions and need no alignment.
- `compare.csv` lists `generated` as the program's value after `np.clip`; for the 61 cells held at a bound, `held_at_bound` is `yes` and the draw before the bound is `np.random.normal`'s output at that stream position.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'Stage1' | `np.random.seed(42)`, then `np.random.normal(-5.8, 0.9, 300)` | — | 0–299 | 277 of 277 |
| F1B2 | , column 'Stage2' | `np.random.seed(42)`, then `np.random.normal(-6.5, 0.8, 600)` | — | 300–599 | 263 of 263 |
| F1B3 | , column 'Stage3' | `np.random.seed(42)`, then `np.random.normal(-8.5, 0.5, 650)` | — | 600–649 | 49 of 49 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `docking_scores.csv` | Supplementary Material 5, copied unchanged |
| `replay.py` | regenerates every cell with NumPy, compares exactly, writes `compare.csv` |
| `compare.csv` | file line, column, stream position, bound flag, published, generated, diff |
| `checks.py` | byte-level comparison, summaries, text statements, Fig. 1B summary, precision, code and preprint checks |
| `make_overlays.py` | measures Fig. 1B in the article PDF and compares it with the file |
| `fetch_sources.py` | downloads the published PDF that the figure scripts read into `sources/` (public PMC Open Access copy, SHA-256 checked); the scripts call it themselves |
| `figure_comparison.csv`, `figure_points.csv` | Fig. 1B comparison per stage, and the measured marks |
| `overlays/figure_1b_replot.png` | the file's values replotted with the measured published marks |
| `screen/` | CSV transcriptions of Supplementary Materials 3 and 6 and their `rngdetect screen` output |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py   # first downloads what it reads into sources/ (fetch_sources.py)
cd rngdetect_replay_kit && python replay.py
```

**Funding stated.** None in the article.
