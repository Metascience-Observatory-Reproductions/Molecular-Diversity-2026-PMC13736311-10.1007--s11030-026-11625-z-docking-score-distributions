"""Compare Fig. 1B of Qie et al. 2026 (violin plot of docking scores per RL stage) with the
values in Supplementary Material 5 (docking_scores.csv).

Reads the article PDF (sources/10.1007--s11030-026-11625-z.pdf; Fig. 1 is one embedded JPEG,
2056 x 804 px), docking_scores.csv and compare.csv (run replay.py first).

* Axis calibration: the panel's own labelled ticks -4 and -10 on the y axis, measured in the
  JPEG's pixels (constants below). Nothing is fitted to the data.
* Published marks, measured per violin (group centres from the x-axis tick marks):
  - the dashed median line and the two dotted quartile lines: rows inside the violin with
    near-black pixels (grey < 70), each line's centre weighted by its dark-pixel count;
  - the outline: in every pixel row, the width of the non-white run through the group centre.
  Written to figure_points.csv.
* File statistics: median and quartiles (NumPy's default linear interpolation), minimum and
  maximum, and a Gaussian kernel density with Scott's bandwidth (sd * n^-1/5), drawn to two
  bandwidths past the extreme values. The density has no width unit on the plot, so its width is
  scaled to the published violin's largest half-width; this scale is the only quantity taken
  from the published marks.
* Output:
  - figure_comparison.csv: one row per stage and statistic;
  - overlays/figure_1b_replot.png (committed): the file's values replotted on the panel's axis,
    with the published marks measured above; no published pixels;
  - sources/overlays_local/figure_1b_overlay.png (not committed: the article's licence, CC
    BY-NC-ND 4.0, does not allow sharing adapted figures): the published panel, and the same
    panel with the file's statistics drawn on top.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from PIL import Image
import io

import fetch_sources

fetch_sources.fetch()   # downloads what this script reads into sources/, if it is not there

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1007--s11030-026-11625-z.pdf"

# Calibration, in pixels of the embedded Fig. 1 JPEG (2056 x 804).
Y_TICK_MINUS4 = 71.0     # centre of the tick mark labelled -4 (dark rows 69-73)
Y_TICK_MINUS10 = 586.0   # centre of the tick mark labelled -10 (dark rows 584-588)
X_AXIS_ROW = 669         # the x axis line; the plot area ends above it
GROUP_X = {"Stage1": 1488, "Stage2": 1697, "Stage3": 1907}   # x-axis tick marks under each label
CROP = (1150, 0, 2056, 804)   # panel B: x0, y0, x1, y1
TOL = 0.03               # kcal/mol, about 2.5 pixel rows (1 row = 6/515 = 0.0117 kcal/mol)


def y_to_value(y):
    return -4.0 + (y - Y_TICK_MINUS4) * (-10.0 + 4.0) / (Y_TICK_MINUS10 - Y_TICK_MINUS4)


def value_to_y(v):
    return Y_TICK_MINUS4 + (v + 4.0) * (Y_TICK_MINUS10 - Y_TICK_MINUS4) / (-10.0 + 4.0)


def load_figure():
    doc = pymupdf.open(PDF)
    for page in doc:
        if "Comparison of docking score distributions" in page.get_text():
            xref = max(page.get_images(), key=lambda im: im[2] * im[3])[0]
            return Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")
    raise SystemExit("Fig. 1 not found in the PDF")


def measure(grey, xc):
    """Published median/quartile lines and outline half-width profile of one violin."""
    top = 40
    strip = grey[top:X_AXIS_ROW, xc - 45:xc + 46] < 70
    count = strip.sum(1)
    clusters = []
    for r in np.where(count >= 4)[0]:
        if clusters and r - clusters[-1][-1] <= 2:
            clusters[-1].append(r)
        else:
            clusters.append([r])
    lines = []
    for c in clusters:
        w = count[c]
        lines.append(((np.array(c) * w).sum() / w.sum() + top, int(w.sum())))
    lines.sort()
    if len(lines) != 3:
        raise SystemExit(f"expected 3 lines at x={xc}, found {len(lines)}")
    half = np.zeros(X_AXIS_ROW - top)
    for k, y in enumerate(range(top, X_AXIS_ROW)):
        row = grey[y, xc - 100:xc + 101] < 235
        if not row[100]:
            continue
        lo = hi = 100
        while lo > 0 and row[lo - 1]:
            lo -= 1
        while hi < 200 and row[hi + 1]:
            hi += 1
        half[k] = (hi - lo + 1) / 2
    ys = np.arange(top, X_AXIS_ROW)
    # keep only the run of rows through the median line (drops the x axis and its ticks)
    k = int(round(lines[1][0])) - top
    lo = hi = k
    while lo > 0 and half[lo - 1] > 0:
        lo -= 1
    while hi < len(half) - 1 and half[hi + 1] > 0:
        hi += 1
    half[:lo] = 0
    half[hi + 1:] = 0
    return {
        "q3_y": lines[0][0], "median_y": lines[1][0], "q1_y": lines[2][0],
        "rows": ys, "half": half, "top_y": ys[lo], "bottom_y": ys[hi],
    }


def kde(values, grid):
    n = len(values)
    bw = values.std(ddof=1) * n ** -0.2
    dens = np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bw) ** 2).sum(1)
    dens[(grid > values.max() + 2 * bw) | (grid < values.min() - 2 * bw)] = 0
    return dens, bw


def main():
    with open(HERE / "docking_scores.csv", newline="") as f:
        rows = list(csv.reader(f))
    file_vals = {name: np.array([float(r[j]) for r in rows[1:] if r[j] != ""])
                 for j, name in enumerate(rows[0])}
    with open(HERE / "compare.csv", newline="") as f:
        cmp_rows = list(csv.DictReader(f))
    reproduced = {name: sum(1 for r in cmp_rows if r["column"] == name and r["diff"] == "0")
                  for name in file_vals}
    # the draws before the bounds were applied (stream of replay.py), for the grey outline
    np.random.seed(42)
    raw = {"Stage1": np.random.normal(-5.8, 0.9, 300), "Stage2": np.random.normal(-6.5, 0.8, 300),
           "Stage3": np.random.normal(-8.5, 0.5, 50)}

    img = load_figure()
    grey = np.asarray(img).astype(float).mean(2)

    comp, points, drawn = [], [], {}
    for name, xc in GROUP_X.items():
        v = file_vals[name]
        m = measure(grey, xc)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        vals_rows = y_to_value(m["rows"].astype(float))
        dens, bw = kde(v, vals_rows)
        scale = m["half"].max() / dens.max()
        model = dens * scale
        r = np.corrcoef(m["half"], model)[0, 1]
        dens_raw, _ = kde(raw[name], vals_rows)
        drawn[name] = dict(m=m, q=(q1, med, q3), model=model, model_raw=dens_raw * scale,
                           vals_rows=vals_rows, bw=bw)
        for stat, file_v, pub_y in [("first quartile", q1, m["q1_y"]), ("median", med, m["median_y"]),
                                    ("third quartile", q3, m["q3_y"])]:
            pub = y_to_value(pub_y)
            comp.append(dict(stage=name, statistic=stat, file_value=f"{file_v:.3f}",
                             published_value=f"{pub:.3f}", diff=f"{pub - file_v:+.3f}",
                             agrees=f"{'yes' if abs(pub - file_v) <= TOL else 'no'} (within {TOL})"))
            points.append(dict(stage=name, mark=stat, pixel_row=f"{pub_y:.1f}", value=f"{pub:.3f}"))
        top, bottom = y_to_value(m["top_y"]), y_to_value(m["bottom_y"])
        for stat, file_v, pub, pub_y in [("outline top vs file maximum", v.max(), top, m["top_y"]),
                                         ("outline bottom vs file minimum", v.min(), bottom, m["bottom_y"])]:
            comp.append(dict(stage=name, statistic=stat, file_value=f"{file_v:.3f}",
                             published_value=f"{pub:.3f}", diff=f"{pub - file_v:+.3f}",
                             agrees=f"two Scott bandwidths = {2 * bw:.3f}"))
            points.append(dict(stage=name, mark=stat.split(" vs")[0], pixel_row=str(pub_y), value=f"{pub:.3f}"))
        comp.append(dict(stage=name, statistic="outline half-width vs file kernel density (correlation)",
                         file_value=f"n = {len(v)}", published_value=f"{int((m['half'] > 0).sum())} pixel rows",
                         diff="", agrees=f"r = {r:.4f}"))
        comp.append(dict(stage=name, statistic="cells reproduced by replay.py", file_value=str(len(v)),
                         published_value="", diff="", agrees=str(reproduced[name])))

    with open(HERE / "figure_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(comp[0]))
        w.writeheader()
        w.writerows(comp)
    with open(HERE / "figure_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(points[0]))
        w.writeheader()
        w.writerows(points)

    n_lines = sum(1 for c in comp if c["statistic"] in ("median", "first quartile", "third quartile")
                  and c["agrees"].startswith("yes"))
    title = (f"Fig. 1B: {n_lines} of 9 median and quartile lines equal the "
             f"Supplementary Material 5 values (\u00b1{TOL} kcal/mol)")

    # ---- committed replot: file values + measured published marks, no published pixels ----
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    pos = {"Stage1": 1, "Stage2": 2, "Stage3": 3}
    for name, d in drawn.items():
        x0, m = pos[name], d["m"]
        k = 0.42 / m["half"].max()            # half-width in x units
        on = d["model"] > 0
        ax.plot(x0 + d["model"][on] * k, d["vals_rows"][on], color="red", lw=1.2)
        ax.plot(x0 - d["model"][on] * k, d["vals_rows"][on], color="red", lw=1.2)
        onr = d["model_raw"] > 0
        ax.plot(x0 + d["model_raw"][onr] * k, d["vals_rows"][onr], color="grey", lw=0.9, ls="--")
        ax.plot(x0 - d["model_raw"][onr] * k, d["vals_rows"][onr], color="grey", lw=0.9, ls="--")
        meas = m["half"] > 0
        ax.plot(x0 + m["half"][meas][::3] * k, d["vals_rows"][meas][::3], ".", color="black", ms=2)
        ax.plot(x0 - m["half"][meas][::3] * k, d["vals_rows"][meas][::3], ".", color="black", ms=2)
        for q, style in zip(d["q"], [":", "--", ":"]):
            ax.hlines(q, x0 - 0.30, x0 + 0.30, color="red", lw=1.6, ls=style)
        for key in ("q1_y", "median_y", "q3_y"):
            ax.plot([x0 + 0.34, x0 + 0.44], [y_to_value(m[key])] * 2, color="black", lw=2)
        vals = file_vals[name]
        ax.plot(np.full(len(vals), x0 - 0.47), vals, "_", color="red", ms=6, mew=0.6)
    ax.plot([], [], color="red", lw=1.2, label="kernel density of the file's values (Scott bandwidth)")
    ax.plot([], [], color="red", lw=1.6, ls="--", label="file median; dotted: quartiles")
    ax.plot([], [], "_", color="red", ms=8, label="file values (all reproduced by replay.py)")
    ax.plot([], [], ".", color="black", ms=4, label="published violin outline, measured")
    ax.plot([], [], color="black", lw=2, label="published median and quartile lines, measured")
    ax.plot([], [], color="grey", lw=0.9, ls="--", label="density of the draws before the bounds")
    ax.set_xlim(0.4, 3.6)
    ax.set_ylim(y_to_value(X_AXIS_ROW), -2.0)
    ax.set_xticks([1, 2, 3], list(pos))
    ax.set_yticks([-4, -6, -8, -10])
    ax.set_ylabel("Docking Score (kcal/mol)")
    ax.set_title(title + "\nreplotted from Supplementary Material 5 with marks measured on the "
                 "published panel", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower left")
    (HERE / "overlays").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(HERE / "overlays" / "figure_1b_replot.png")
    plt.close(fig)

    # ---- local overlay on the published panel (not committed) ----
    x0c, y0c, x1c, y1c = CROP
    crop = np.asarray(img)[y0c:y1c, x0c:x1c]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), dpi=110)
    for a in axes:
        a.imshow(crop, extent=(x0c, x1c, y1c, y0c))
        a.set_xticks([])
        a.set_yticks([])
    axes[0].set_title("Fig. 1B as published", fontsize=9)
    a = axes[1]
    for name, d in drawn.items():
        xc, m = GROUP_X[name], d["m"]
        on = d["model"] > 0
        yy = value_to_y(d["vals_rows"][on])
        a.plot(xc + d["model"][on], yy, color="red", lw=1)
        a.plot(xc - d["model"][on], yy, color="red", lw=1)
        for q, style in zip(d["q"], [":", "--", ":"]):
            a.hlines(value_to_y(q), xc - 75, xc + 75, color="red", lw=1.5, ls=style)
    a.plot([], [], color="red", lw=1, label="kernel density of the file's values")
    a.plot([], [], color="red", lw=1.5, ls="--", label="file median; dotted: quartiles")
    a.legend(fontsize=7, loc="lower left")
    a.set_title(title, fontsize=8)
    out = HERE / "sources" / "overlays_local"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "figure_1b_overlay.png")
    plt.close(fig)

    for c in comp:
        print(f"{c['stage']}: {c['statistic']}: file {c['file_value']}, published {c['published_value']}"
              f"{', diff ' + c['diff'] if c['diff'] else ''}; {c['agrees']}")
    print(f"\n{title}")


if __name__ == "__main__":
    main()
