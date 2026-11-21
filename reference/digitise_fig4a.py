"""Read the values of Fig. 4a off the published figure, since the paper prints no table of them.

Renders page 11 of the paper's PDF with PyMuPDF, then works in pixels:
  1. the tick marks on both value axes and on the month axis (dark ticks on the left and bottom, red on the right);
  2. at each month, the rows where the black lines (fair RPSS) and red lines (fair RPS) cross;
  3. a straight-line map from pixel row to value, fixed by the tick marks.
Where two lines cross at the same month they share one value. Writes fig4a_digitised.csv next to this file.

Usage: python reference/digitise_fig4a.py PAPER.pdf [--check]
The PDF is open access at https://doi.org/10.1175/MWR-D-20-0067.1. --check also saves data/fig4a_digitised_check.png,
the panel with every detected point marked (not tracked: it is the paper's figure).
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

PAGE, DPI = 10, 300                       # page 11 of the PDF, zero-based
PANEL = (0.205, 0.083, 0.795, 0.245)      # Fig. 4a panel as fractions of the page (left, top, right, bottom)
LEFT_TICKS = np.arange(0, 1.01, 0.2)      # fair RPSS axis
RIGHT_TICKS = np.arange(0, 0.61, 0.2)     # fair RPS axis


def groups(mask_1d, gap):
    """(first, last) index of each run of True values, joining runs closer than gap."""
    idx = np.flatnonzero(mask_1d)
    if idx.size == 0:
        return []
    return [(g[0], g[-1]) for g in np.split(idx, np.flatnonzero(np.diff(idx) > gap) + 1)]


def runs(mask_1d, gap):
    """Centres of runs of True values, joining runs closer than gap."""
    return [(a + b) / 2 for a, b in groups(mask_1d, gap)]


def lines(found, want, thin):
    """Line centres from runs found at one month. If fewer than wanted, two lines touch: a run thicker than
    one line (thin) is split into its top and bottom line; otherwise the lines coincide there."""
    found = sorted(found)
    while len(found) < want:
        k = max(range(len(found)), key=lambda i: found[i][1] - found[i][0])
        a, b = found[k]
        if b - a + 1 < 1.6 * thin:
            break
        found[k:k + 1] = [(a, a + thin - 1), (b - thin + 1, b)]
    return [(a + b) / 2 for a, b in found]


def axis_map(tick_rows, values):
    """Pixel row -> value, from a least-squares line through the tick marks (rows increase downwards)."""
    assert len(tick_rows) == len(values), f"found {len(tick_rows)} ticks, expected {len(values)}"
    slope, offset = np.polyfit(sorted(tick_rows, reverse=True), values, 1)
    return lambda row: slope * row + offset


def digitise(pdf):
    page = pymupdf.open(pdf)[PAGE]
    pix = page.get_pixmap(dpi=DPI)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = img.size
    img = img.crop((int(PANEL[0] * w), int(PANEL[1] * h), int(PANEL[2] * w), int(PANEL[3] * h)))
    a = np.asarray(img).astype(int)
    s = img.width / 1000                                           # pixel scale relative to a 1000-px-wide panel
    dark = a.max(-1) < 150                                         # black and grey, not red
    red = (a[..., 0] > 170) & (a[..., 1] < 150) & (a[..., 2] < 150) & (a[..., 0] - a[..., 1] > 60)

    # value axes: the left axis is the darkest column in the left fifth; ticks stick out to its left
    left_x = int(np.argmax(dark[:, : img.width // 5].sum(0)))
    left_ticks = runs(dark[:, left_x - int(12 * s): left_x - int(2 * s)].any(1), gap=int(3 * s))
    to_rpss = axis_map(left_ticks, LEFT_TICKS)
    right_x = img.width * 4 // 5 + int(np.argmax(red[:, img.width * 4 // 5:].sum(0)))
    right_ticks = runs(red[:, right_x + int(2 * s): right_x + int(12 * s)].any(1), gap=int(3 * s))
    to_rps = axis_map(right_ticks, RIGHT_TICKS)

    # month axis: the bottom axis is the darkest row below the zero tick; month ticks hang under it
    zero_row = int(max(left_ticks))
    bottom_y = zero_row + int(np.argmax(dark[zero_row:, left_x:right_x].sum(1)))
    months = runs(dark[bottom_y + int(2 * s): bottom_y + int(10 * s), left_x + int(5 * s): right_x].any(0), gap=int(3 * s))
    months = [left_x + int(5 * s) + m for m in months]
    assert len(months) == 12, f"found {len(months)} month ticks"

    rows, marks = [], []
    rpss_band = [r for r in range(img.height) if -0.02 < to_rpss(r) < 0.62]      # below the legend
    rps_band = [r for r in range(img.height) if 0.25 < to_rps(r) < 0.47]       # below the red legend
    cols = [slice(int(x - 6 * s), int(x + 6 * s) + 1) for x in months]
    black_runs = [groups(dark[rpss_band, c].any(1), gap=int(3 * s)) for c in cols]
    red_runs = [groups(red[rps_band, c].any(1), gap=int(3 * s))[1:] for c in cols]   # the first is the "R" line
    # thickness of one line: the median run where all lines are apart
    thin_black = int(np.median([b - a + 1 for g in black_runs if len(g) == 2 for a, b in g]))
    thin_red = int(np.median([b - a + 1 for g in red_runs if len(g) == 2 for a, b in g]))
    for m, x in enumerate(months, start=1):
        black = [rpss_band[0] + c for c in lines(black_runs[m - 1], 2, thin_black)]    # top first = higher value
        reds = [rps_band[0] + c for c in runs(red[rps_band, cols[m - 1]].any(1), gap=int(3 * s))[:1]]
        reds += [rps_band[0] + c for c in lines(red_runs[m - 1], 2, thin_red)]
        assert 1 <= len(black) <= 2 and 2 <= len(reds) <= 3, (m, black, reds)
        s5, s7 = black[0], black[-1]                   # the monthly climatology scores higher (paper, Sect. 3c)
        ref, r7, r5 = reds[0], reds[1], reds[-1]       # reference RPS on top, then setup 7, then setup 5
        rows.append({"month": m, "fair_rpss_setup5": to_rpss(s5), "fair_rpss_setup7": to_rpss(s7),
                     "fair_rps_setup5": to_rps(r5), "fair_rps_setup7": to_rps(r7), "rps_climatology": to_rps(ref)})
        marks += [(x, y) for y in (s5, s7, r5, r7, ref)]
    return rows, img, marks


if __name__ == "__main__":
    rows, img, marks = digitise(sys.argv[1])
    out = Path(__file__).with_name("fig4a_digitised.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows({k: (v if k == "month" else f"{v:.3f}") for k, v in r.items()} for r in rows)
    # the figure is consistent with itself if fair RPSS = 1 - fair RPS / reference RPS at every point
    err = [abs(r[f"fair_rpss_setup{k}"] - (1 - r[f"fair_rps_setup{k}"] / r["rps_climatology"])) for r in rows for k in (5, 7)]
    assert max(err) < 0.01, f"readings disagree with each other by up to {max(err):.3f}: check the panel crop"
    print(f"wrote {out}; black and red lines agree to within {max(err):.3f} (mean {np.mean(err):.3f})")
    if "--check" in sys.argv:
        draw = ImageDraw.Draw(img)
        for x, y in marks:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(0, 160, 0), width=2)
        path = Path(__file__).parents[1] / "data" / "fig4a_digitised_check.png"
        img.save(path)
        print(f"wrote {path}")
