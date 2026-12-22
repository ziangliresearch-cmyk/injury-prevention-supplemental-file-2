"""Draw the figures for the school swimming analysis.

Run after run_model.py. Plots read results.json and psa.npz beside this file.
All figures use black, white and hatching, with different line styles and markers.
"""
import math
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import PercentFormatter

from model_core import BASE, GDP, trend
from run_model import official_path

here = Path(__file__).resolve().parent
out = here / "figures"
out.mkdir(exist_ok=True)
data = json.loads((here / "results.json").read_text(encoding="utf-8"))
draws = np.load(here / "psa.npz")
ink = accent = "black"
for face in ("Arial", "Liberation Sans", "DejaVu Sans"):
    try:
        font_manager.findfont(face, fallback_to_default=False)
        break
    except ValueError:
        continue
mpl.rcParams.update({"font.family": face, "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
                     "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False,
                     "axes.labelpad": 4, "hatch.linewidth": .42})


def canvas(h):
    return plt.figure(figsize=(174 / 25.4, h / 25.4), facecolor="white")


def finish(fig, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None})
    if not name.startswith("FigS"):
        fig.savefig(out / (name + ".eps"), format="eps")
        fig.savefig(out / (name + ".tif"), dpi=1200, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / (name + ".png"), dpi=400)
    plt.close(fig)


def tag(fig, x, y, c):
    fig.text(x, y, c, fontsize=11, weight="bold", va="top", ha="left")


# Four living states and one absorbing state. Continuing in place is implicit.
fig=canvas(106)
ax=fig.add_axes([0,0,1,1],xlim=(0,174),ylim=(0,106))
ax.axis('off')
def label(x,y,txt,sz=8.5,bold=False,colour=ink,cut=False):
    ax.text(x,y,txt,ha='center',va='center',fontsize=sz,linespacing=1.2,
            weight='bold' if bold else 'normal',color=colour,zorder=7,
            bbox={'facecolor':'white','edgecolor':'none','pad':1.5} if cut else None)
def box(x,y,w,h,txt,on=False,fill=None):
    ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor=fill or ('white' if on else 'white'),
                           edgecolor=accent if on else ink,lw=1.7 if on else .85,zorder=4))
    label(x,y,txt,9,True)
def arrow(pts,dash=False):
    if len(pts)>2:ax.plot(*zip(*pts[:-1]),color=ink,ls='--' if dash else '-',lw=.8,zorder=2)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',lw=.84,mutation_scale=9,
                                 color=ink,shrinkA=0,shrinkB=.4,ls='--' if dash else '-',zorder=3))
# Source boxes are allocations at the start of cycle 1.
for x,txt in [(21,'Controls unable to swim\nand pupils who fail'),(67,'New passers in\nthe school arm'),(153,'Prior swimmers\nin both arms')]:
    label(x,98,txt,8.5,True)
for x,txt in [(21,'Never learned'),(67,'School-taught\nskill retained'),(111,'School-taught\nskill lost'),(153,'Learned outside\nschool')]:
    box(x,51,32,16,txt,x in (67,153))
for x in (14,61,160):arrow([(x,92),(x,59)],True)
arrow([(28,59),(28,84),(153,84),(153,59)])
label(91,84,'Outside learning, h',8.5,False,ink,True)
arrow([(73,59),(73,72),(144,72),(144,59)])
label(109,72,'Outside learning, h × (1 − c)',8.5,False,ink,True)
arrow([(83,51),(95,51)])
label(89,56,'Loss',8.1)
arrow([(127,51),(137,51)])
label(132,56,'h')
box(87,11,164,13,'Death from drowning',fill='white')
for x,txt in zip([21,67,111,153],['m','m × Rs','m','m × R']):
    arrow([(x,43),(x,17.5)])
    label(x,30,txt,9,False,ink,True)
finish(fig, "Fig1")


# Figure 2. Largest risk ratio compatible with the benchmark, by baseline drowning risk.
fig = canvas(108)
ax = fig.add_axes([.085, .115, .69, .82])
x = np.array(data["map"]["control_deaths"])
for cost, ls, lab in ((300, "-", "CNY 300"), (376, "--", "CNY 376\n(reference)"), (576, "-.", "CNY 576\n(new pool)")):
    y = np.array([np.nan if v is None else v for v in data["map"]["curves"][str(cost)]])
    ax.plot(x, y, ls=ls, color=ink, lw=1.6)
    ax.text(x[-1] + 1, y[-1] + {300: .014, 376: -.012}.get(cost, 0), lab, va="center", ha="left", fontsize=8.2, clip_on=False)
for r, lab, dy in ((.370, "0.370, three countries", .020), (.348, "0.348, Guangxi deaths", -.022)):
    ax.axhline(r, color=ink, lw=.6, ls=":")
    ax.text(95, r + dy, lab, va="center", ha="left", fontsize=8.2, clip_on=False)
s = data["map"]["settings"]
for name, mark, ha in (("Urban", "s", "center"), ("Rural", "o", "center")):
    ax.axvline(s[name], color=ink, lw=.45, ls=(0, (1, 3)))
    ax.plot(s[name], BASE["RR"], mark, mfc="white", mec=ink, mew=1.1, ms=7, zorder=5)
    shift = {"right": 1.6, "left": -1.6}.get(ha, 0)
    ax.text(s[name] + shift, .862, name, ha=ha, va="bottom", fontsize=8.4, clip_on=False)
box = dict(fc="white", ec="none", pad=1.5)
ax.text(74, .17, "Benchmark met\nbelow each line", fontsize=8.4, ha="center", va="center", bbox=box)
ax.text(7.1, .66, "Benchmark\nnot met\nabove\neach line", fontsize=8.4, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=.2))
ax.set(xlim=(0, 94), ylim=(0, .85), xlabel="Drowning deaths per 100,000 pupils at ages 9–22 without the course",
       ylabel="Risk ratio, swimmers versus non-swimmers")
finish(fig, "Fig2")

# Figure 3. One-way ranges for rural pupils and acceptability curves.
fig = canvas(190)
tag(fig, .003, .994, "a")
ax = fig.add_axes([.425, .575, .555, .385])
ow = sorted(data["one_way_rural"].items(), key=lambda p: p[1]["high"] - p[1]["low"])
base = data["trajectories"]["Rural"]["reference"]["ICER"] / 1000
CUT = 385
for i, (name, v) in enumerate(ow):
    lo, hi = v["low"] / 1000, v["high"] / 1000
    tip = min(hi, CUT)
    ax.barh(i, base - lo, left=lo, height=.58, facecolor="white", edgecolor=ink, hatch="////", lw=.65)
    ax.barh(i, tip - base, left=base, height=.58, facecolor="white", edgecolor=ink, hatch="....", lw=.65)
    if hi > CUT:  # break mark on the truncated bar
        for gap in (360, 366):
            ax.plot([gap - 3, gap + 3], [i - .40, i + .40], color=ink, lw=.9, zorder=8)
        ax.fill([357, 363, 369, 363], [i - .40, i + .40, i + .40, i - .40], color="white", lw=0, zorder=7)
    line = 2 * GDP / 1000
    right = line + 5 if tip + 5 > line - 26 and tip < line else tip + 5
    for xx, t, ha in ((lo - 5, f"{lo:.0f}", "right"), (right, f"{hi:.0f}" + ("†" if hi > CUT else ""), "left")):
        ax.text(xx, i, t, ha=ha, va="center", fontsize=8, zorder=6, bbox=dict(fc="white", ec="none", pad=.35))
ax.axvline(base, color=ink, lw=.85)
ax.axvline(2 * GDP / 1000, color=ink, lw=1.1, ls="-.", zorder=0)
ax.set(ylim=(-.72, len(ow) - .32), xlim=(0, 420), xticks=[0, 100, 200, 300, 400])
ax.set_yticks(range(len(ow)), [n for n, _ in ow], fontsize=8)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0, pad=6)
ax.set_xlabel("Cost per QALY gained (thousand CNY)")
fig.legend(handles=[Rectangle((0, 0), 1, 1, fc="white", ec=ink, hatch="////"), Rectangle((0, 0), 1, 1, fc="white", ec=ink, hatch="...."),
                    Line2D([], [], color=ink, lw=.85), Line2D([], [], color=ink, lw=1.1, ls="-.")],
           labels=["Below reference case", "Above reference case", "Reference case", "2 × GDP per capita"], ncol=4,
           loc="center", bbox_to_anchor=(.52, .493), fontsize=8.2, columnspacing=1.6)
tag(fig, .003, .455, "b")
ax = fig.add_axes([.085, .075, .70, .335])
for m in (1, 2, 3):
    ax.axvline(m * GDP / 1000, ls=":", color=ink, lw=.7)
    ax.text(m * GDP / 1000, 1.02, f"{m}×", ha="center", va="bottom")
curves = (("Rural_primary", "-", "Rural, primary", "o"), ("Combined_primary", "--", "All pupils, primary", "s"),
          ("Urban_primary", "-.", "Urban, primary", "^"), ("Rural_extended", (0, (1, 1.2)), "Rural, extended", "D"))
lam = draws["lams"] / 1000
for key, ls, lab, mark in curves:
    c = draws[key + "_ceac"]
    ax.plot(lam, c, ls=ls, color=ink, lw=1.5)
    for m in (1, 2, 3):
        ax.plot(m * GDP / 1000, data["psa"][key]["benefit"][f"{m}x"]["probability"], mark, mfc="white", mec=ink, ms=5.2, zorder=5)
    ax.text(606, c[-1] + {"Rural_primary": .022, "Combined_primary": -.018, "Urban_primary": -.02}.get(key, 0), lab, va="center", fontsize=8.2, clip_on=False)
ax.set(xlim=(0, 600), ylim=(0, 1), xlabel="Willingness to pay (thousand CNY per QALY)", ylabel="Probability cost-effective")
ax.yaxis.set_major_formatter(PercentFormatter(1))
finish(fig, "Fig3")

# Figure S1. Mortality paths at ages 10-14, relative to 2021.
fig = canvas(86)
ax = fig.add_axes([.085, .14, .56, .80])
yrs = np.arange(2021, 2044)
P = {
    "2021 rates held": (lambda y: 1.0, "-", "o"),
    "Falls to 2026, then constant": (lambda y: trend({**BASE, "post": 0.0}, 12, y), "--", "s"),
    "Falls to 2026, then 2.1% a year (reference)": (lambda y: trend(BASE, 12, y), (0, (5, 1.5, 1, 1.5, 1, 1.5)), "^"),
    "Reported falls to 2024, then 2.1% a year": (lambda y: {2021: 1, 2022: 3.04 / 3.29, 2023: 3.04 / 3.29 * .74}.get(y) or official_path(12, y), "-.", "D"),
    "Falls continued throughout": (lambda y: trend({**BASE, "flat": 2100}, 12, y), ":", "v"),
}
off = {"Falls to 2026, then 2.1% a year (reference)": .018, "Reported falls to 2024, then 2.1% a year": -.022}
for lab, (f, ls, mark) in P.items():
    v = [f(int(y)) for y in yrs]
    ax.plot(yrs, v, ls=ls, color=ink, lw=1.4, marker=mark, mfc="white", mec=ink, ms=4.2, markevery=4)
    ax.text(2043.5, v[-1] + off.get(lab, 0), lab, va="center", fontsize=8, clip_on=False)
ax.set(xlim=(2021, 2043), ylim=(0, 1.05), xlabel="Calendar year", ylabel="Drowning mortality relative to 2021, ages 10–14", xticks=range(2021, 2044, 4))
finish(fig, "FigS1")

# Figure S2. Cost-effectiveness plane, rural pupils.
fig = canvas(104)
ax = fig.add_axes([.10, .12, .86, .84])
q, c = draws["Rural_primary_qaly"] * 1000, draws["Rural_primary_cost"]
ax.scatter(q, c, s=1.2, color=ink, alpha=.25, lw=0, rasterized=True)
xx = np.array([0, 8])
for m, ls in ((1, ":"), (2, "-."), (3, "--")):
    ax.plot(xx, m * GDP * xx / 1000, ls=ls, color=ink, lw=1.1, label=f"{m} × GDP per capita")
ax.axvline(0, color=ink, lw=.6)
ax.set(xlim=(math.floor(q.min()), math.ceil(q.max())), ylim=(0, 100 * math.ceil(c.max() / 100)), xlabel="Incremental QALYs per 1,000 pupils", ylabel="Incremental cost per pupil (CNY)")
ax.legend(loc="upper left", fontsize=8.2, frameon=False)
finish(fig, "FigS2")
