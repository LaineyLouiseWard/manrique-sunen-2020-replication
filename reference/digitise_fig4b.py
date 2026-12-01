"""Read the fair CRPSS values of Fig. 4b (the two black lines) off the published figure, as digitise_fig4a.py does
for Fig. 4a. The red fair CRPS lines of Fig. 4b lie on top of each other in most months, so they are not read.

Usage: python reference/digitise_fig4b.py PAPER.pdf [--check]
--check also saves data/fig4b_digitised_check.png, the panel with every detected point marked.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from digitise_fig4a import DPI, LEFT_TICKS, PAGE, axis_map, groups, lines, runs

PANEL = (0.205, 0.249, 0.795, 0.411)      # Fig. 4b panel as fractions of the page (left, top, right, bottom)


def digitise(pdf):
    page = pymupdf.open(pdf)[PAGE]
    pix = page.get_pixmap(dpi=DPI)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = img.size
    img = img.crop((int(PANEL[0] * w), int(PANEL[1] * h), int(PANEL[2] * w), int(PANEL[3] * h)))
    a = np.asarray(img).astype(int)
    s = img.width / 1000
    dark = a.max(-1) < 150                                         # black and grey, not red
    red = (a[..., 0] > 170) & (a[..., 1] < 150) & (a[..., 2] < 150) & (a[..., 0] - a[..., 1] > 60)

    left_x = int(np.argmax(dark[:, : img.width // 5].sum(0)))
    left_ticks = runs(dark[:, left_x - int(12 * s): left_x - int(2 * s)].any(1), gap=int(3 * s))
    to_crpss = axis_map(left_ticks, LEFT_TICKS)
    right_x = img.width * 4 // 5 + int(np.argmax(red[:, img.width * 4 // 5:].sum(0)))
    zero_row = int(max(left_ticks))
    bottom_y = zero_row + int(np.argmax(dark[zero_row:, left_x:right_x].sum(1)))
    months = runs(dark[bottom_y + int(2 * s): bottom_y + int(10 * s), left_x + int(5 * s): right_x].any(0), gap=int(3 * s))
    months = [left_x + int(5 * s) + m for m in months]
    assert len(months) == 12, f"found {len(months)} month ticks"

    band = [r for r in range(img.height) if -0.02 < to_crpss(r) < 0.45]           # below the legend
    cols = [slice(int(x - 6 * s), int(x + 6 * s) + 1) for x in months]
    black_runs = [groups(dark[band, c].any(1), gap=int(3 * s)) for c in cols]
    thin = int(np.median([b - a + 1 for g in black_runs if len(g) == 2 for a, b in g]))
    rows, marks = [], []
    for m, x in enumerate(months, start=1):
        black = [band[0] + c for c in lines(black_runs[m - 1], 2, thin)]          # top first = higher value
        assert 1 <= len(black) <= 2, (m, black)
        s5, s7 = black[0], black[-1]                   # the monthly climatology scores higher (paper, Sect. 3c)
        rows.append({"month": m, "fair_crpss_setup5": to_crpss(s5), "fair_crpss_setup7": to_crpss(s7)})
        marks += [(x, y) for y in (s5, s7)]
    return rows, img, marks


if __name__ == "__main__":
    rows, img, marks = digitise(sys.argv[1])
    out = Path(__file__).with_name("fig4b_digitised.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows({k: (v if k == "month" else f"{v:.3f}") for k, v in r.items()} for r in rows)
    print(f"wrote {out}")
    if "--check" in sys.argv:
        draw = ImageDraw.Draw(img)
        for x, y in marks:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(0, 160, 0), width=2)
        path = Path(__file__).parents[1] / "data" / "fig4b_digitised_check.png"
        img.save(path)
        print(f"wrote {path}")
