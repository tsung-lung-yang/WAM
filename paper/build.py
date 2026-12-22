"""Figures, tables and number macros of the paper, all from the text output of scripts/clean_analysis.py.

    python paper/build.py                 # draft: main numbers = exploration runs, marked as such everywhere
    python paper/build.py --main conf     # needs paper/data/conf.txt = saved output of clean_analysis.py --set conf
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--main", choices=("explore", "conf"), default="conf")
ap.add_argument("--lang", choices=("en", "zh"), default="en", help="zh: figures and tables of main_zh.tex; needs --font-dir")
ap.add_argument("--font-dir", default="/tmp/cjk", help="folder with NotoSansTC-Regular.otf and NotoSansTC-Bold.otf")
A = ap.parse_args()
ZH = {l.split("\t")[0]: l.split("\t")[1] for l in (P / "zh" / "zh.tsv").read_text(encoding="utf-8").splitlines() if "\t" in l} if A.lang == "zh" else {}
SFX = "_zh" if A.lang == "zh" else ""
FIG = P / ("fig" + SFX)
FIG.mkdir(exist_ok=True)


def L(s):
    """Label in the language of this build. Missing translations stop the build."""
    if A.lang == "en":
        return s
    if s.replace("\n", "|") not in ZH:
        raise SystemExit(f"zh/zh.tsv has no entry for: {s!r}")
    return ZH[s.replace("\n", "|")].replace("|", "\n")


FACTS = json.loads((P / "data" / "facts.json").read_text())
MON = ["V", "V2", "I", "P", "WG1", "WG2"]
SINGLE = MON[:4]
NAME = {"V": "Value", "V2": "Value rise", "I": "Imagined change", "P": "Feature probe", "WG1": "WAM-Guard"}
SHOW = {"A0": "Original (5 steps)", "A0 noise 2": "Original, new noise", "1 step": "1 step", "3 steps": "3 steps", "caching": "Caching",
        "5 bit": "5-bit weights", "128 px": "128 px input", "48 px": "48 px input"}
EFF = ("1 step", "3 steps", "caching", "5 bit")
NAME_EN = dict(NAME)
NAME, SHOW = {k: L(v) for k, v in NAME.items()}, {k: L(v) for k, v in SHOW.items()}
F = r"[-+]?\d+\.\d+"


def parse(f):
    o, H, group, mech, pred, sec = {"H": {}}, None, None, {}, {}, None
    for l in f.read_text().splitlines():
        if m := re.match(r"T = (\d+)", l):
            o["T"] = int(m[1])
        if "over before" in l or l.startswith("1."):
            sec = "over"
            continue
        if sec == "over" and "%" in l:
            o["over"] = {k.strip(): int(v) for k, v in re.findall(r"([^,]+?) (\d+)%", l)}
            sec = None
        if m := re.match(r"\s+H = (\d+).*fit: (\d+) successes, (\d+) failures", l):
            H = int(m[1])
            o["H"][H] = dict(fit=(int(m[2]), int(m[3])), row={}, matched={}, diff={})
        if l.startswith("3."):
            H = None
        if H:
            h = o["H"][H]
            if m := re.match(r"\s{3}(\S.*?)\s+(\d+)/(\d+)\s+(.*?)\s+(yes|no)$", l):
                v = re.findall(rf"({F}) ({F})/({F})", m[4])
                h["row"][m[1]] = dict(n=(int(m[2]), int(m[3])), flag=m[5] == "yes", **{k: tuple(map(float, q)) for k, q in zip(MON, v)})
            elif m := re.match(rf"\s{{3}}(\S.*?)\s+((?:{F}\s*){{6}})$", l):
                h["matched"][m[1]] = dict(zip(MON, map(float, m[2].split())))
            elif m := re.match(r"\s+mean over (.*): WAM-Guard", l):
                group = "all" if m[1].startswith("all") else "eff"
            elif m := re.match(r"\s+(WG\d) - (\w+)\s+(.*)", l):
                q = re.findall(rf"({F}) \[({F}), ({F})\]", m[3])
                h["diff"][(group, m[1], m[2])] = dict(zip(("auroc", "det", "cov", "matched"), [tuple(map(float, t)) for t in q]))
        if m := re.match(r"\s+--- (A0|efficient)", l):
            sec = m[1]
            mech.setdefault(sec, dict(corr={}, alarms={}, types={}))
        if sec in mech:
            g = mech[sec]
            if m := re.match(rf"\s+(V2|I)\s+(I|P)\s+successes ({F})\s+failures ({F})", l):
                g["corr"][(m[1], m[2])] = (float(m[3]), float(m[4]))
            elif m := re.match(r"\s+(none|[VIP2+]+)\s+(\d+)%\s+(\d+%|-)\s+(\d+)%\s+(\d+%|-)", l):
                c = lambda s: 0 if s == "-" else int(s[:-1])
                g["alarms"][m[1]] = (int(m[2]), c(m[3]), int(m[4]), c(m[5]))
            elif m := re.search(rf"combined: independent ({F}), observed ({F})", l):
                g["d"] = (float(m[1]), float(m[2]))
            elif m := re.match(rf"\s+all three ({F})\s+without V2 ({F})\s+without I ({F})\s+without P ({F})", l):
                g["ablate"] = tuple(float(m[i]) for i in range(1, 5))
            elif m := re.match(r"\s+([a-z_]+)\s+(\d+)\s+((?:\d+%\s*){5})", l):
                g["types"][m[1]] = (int(m[2]), dict(zip(("V2", "I", "P", "WG1", "WG2"), map(int, re.findall(r"\d+", m[3])))))
            elif m := re.match(rf"\s+(HOLDS|fails|n/a)?\s*(M\d\w?.*?): ({F}) \[({F}), ({F})\]", l):
                pred.setdefault(sec, []).append((m[2], m[1], *map(float, m.groups()[2:])))
    o["mech"], o["pred"] = mech, pred
    return o


D = {"explore": parse(P / "data" / "explore.txt")}
if (P / "data" / "conf.txt").exists():
    D["conf"] = parse(P / "data" / "conf.txt")
    D["conf200"] = parse(P / "data" / "conf200.txt")
X = D[A.main]
T = X["T"]
R = X["H"][T]
SETS = [s for s in ("A0", "A0 noise 2", "1 step", "3 steps", "caching", "5 bit", "128 px", "48 px") if s in R["row"]]
mean = lambda f, ss=None: float(np.mean([f(s) for s in (ss or SETS)]))
AU = {m: mean(lambda s: R["row"][s][m][0]) for m in MON}
COV = {m: mean(lambda s: R["row"][s][m][1]) for m in MON}
DET = {m: mean(lambda s: R["row"][s][m][2]) for m in MON}
MAT = {m: mean(lambda s: R["matched"][s][m]) for m in MON}
effs = [s for s in SETS if s in EFF]
MATE = {m: mean(lambda s: R["matched"][s][m], effs) for m in MON}
AUE = {m: mean(lambda s: R["row"][s][m][0], effs) for m in MON}

# ------------------------------------------------------------------------------------------------------------- figures
INK, SUB, GRID = "#191919", "#5f5f5f", "#e4e4e4"
COL = {"WG1": "#257de0", "I": "#f47230", "P": "#00b894", "V2": "#8a8a8a", "V": "#c4c4c4"}
MARK = {"WG1": "o", "I": "s", "P": "D", "V2": "^", "V": "v"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": SUB, "axes.linewidth": .6, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": INK, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.width": .6, "ytick.major.width": 0, "savefig.bbox": "tight", "savefig.pad_inches": .02})
if A.lang == "zh":
    from matplotlib import font_manager
    for w in ("Regular", "Bold"):
        font_manager.fontManager.addfont(f"{A.font_dir}/NotoSansTC-{w}.otf")
    plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 8, "axes.unicode_minus": False, "pdf.fonttype": 3})
DRAFT = A.main == "explore"


def save(fig, n):
    if DRAFT:
        fig.text(.01, 1.06, L("draft: exploration runs"), ha="left", va="bottom", fontsize=5.5, color="#c33")
    fig.savefig(FIG / f"{n}.pdf")
    fig.savefig(FIG / f"{n}.png", dpi=170)
    plt.close(fig)


pct = lambda v: f"{100 * v:.0f}%"
# 1. main result: mean bars + every setting
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.35), gridspec_kw=dict(width_ratios=(1, 1.55), wspace=.42))
o = ["WG1", "P", "I", "V2", "V"]
o = ["WG1"] + sorted(SINGLE, key=lambda m: -MAT[m])
for i, m in enumerate(o):
    a.barh(-i, 100 * MAT[m], height=.62, color=COL["WG1"] if m == "WG1" else "#c9c9c9")
    a.text(100 * MAT[m] + 1.5, -i, pct(MAT[m]), va="center", fontsize=8.5 if m == "WG1" else 7.5, fontweight="bold" if m == "WG1" else "normal")
a.set_yticks([-i for i in range(5)], [NAME[m] for m in o])
a.get_yticklabels()[0].set_fontweight("bold")
a.set_xlim(0, 100)
a.set_xlabel(L("failures caught at 10% false alarms (%)"))
a.set_title(L("(a) Average over all settings"), loc="left", fontsize=8, fontweight="bold")
for i, s in enumerate(SETS):
    v = R["matched"][s]
    b.plot([100 * min(v[m] for m in SINGLE), 100 * v["WG1"]], [-i, -i], color=GRID, lw=1.4, zorder=1)
    for m in ("V", "V2", "P", "I", "WG1"):
        b.plot(100 * v[m], -i, MARK[m], color=COL[m], ms=7 if m == "WG1" else 5, mec="white", mew=.7, zorder=3 if m == "WG1" else 2)
b.set_yticks([-i for i in range(len(SETS))], [SHOW[s] for s in SETS])
b.set_xlim(0, 100)
b.set_ylim(-len(SETS) + .4, .6)
b.set_xlabel(L("failures caught at 10% false alarms (%)"))
b.set_title(L("(b) Every setting"), loc="left", fontsize=8, fontweight="bold")
b.legend(handles=[Line2D([], [], marker=MARK[m], color="none", mfc=COL[m], mec="white", ms=6, label=NAME[m]) for m in ("V", "V2", "I", "P", "WG1")],
         loc="upper center", bbox_to_anchor=(.42, -.27), ncol=5, frameon=False, fontsize=6.8, handletextpad=.1, columnspacing=.9)
for x in (a, b):
    x.grid(axis="x", color=GRID, lw=.6)
    x.set_axisbelow(True)
    x.spines["left"].set_visible(False)
save(fig, "main")

# 2. operating point with the inherited alarm level
fig, a = plt.subplots(figsize=(3.4, 2.15))
off = {"V": (8, -3), "V2": (-7, 3), "I": (8, -3), "P": (0, 8), "WG1": (0, 8)}
for m in ("V", "V2", "I", "P", "WG1"):
    x, y = 100 * (1 - COV[m]), 100 * DET[m]
    a.plot(x, y, MARK[m], color=COL[m], ms=9 if m == "WG1" else 7, mec="white", mew=.8)
    a.annotate(NAME[m], (x, y), xytext=off[m], textcoords="offset points", fontsize=7.5, fontweight="bold" if m == "WG1" else "normal", ha="left" if off[m][0] > 0 else "right" if off[m][0] < 0 else "center")
a.axvline(10, color=SUB, lw=.7, ls=(0, (3, 3)))
a.text(10.4, 3, L("intended\n10%"), fontsize=6.5, color=SUB)
a.set_xlim(0, 40), a.set_ylim(0, 80)
a.set_xlabel(L("false alarms on successful episodes (%)"))
a.set_ylabel(L("failures caught (%)"))
a.grid(color=GRID, lw=.6), a.set_axisbelow(True)
save(fig, "operating")

# 3. over time
fig, a = plt.subplots(figsize=(3.4, 2.05))
hs = sorted(X["H"])
series = {m: [mean(lambda s, h=h: X["H"][h]["row"][s][m][0]) for h in hs] for m in ("V2", "I", "P", "WG1")}
for m, v in series.items():
    a.plot(hs, v, "-", marker=MARK[m], color=COL[m], lw=2.2 if m == "WG1" else 1.6, ms=6, mec="white", mew=.7)
ends = sorted(series, key=lambda m: series[m][-1])
y = -1
for m in ends:
    y = max(series[m][-1] - .004, y + .025)
    a.annotate(NAME[m], (hs[-1], series[m][-1]), xytext=(hs[-1] + .5, y), fontsize=7.2, va="center", fontweight="bold" if m == "WG1" else "normal")
a.set_xlim(hs[0] - .4, hs[-1] + 4.6)
a.set_xticks(hs, [f"{h}" for h in hs])
a.set_ylim(min(.6, min(min(v) for v in series.values()) - .02), .9)
a.set_xlabel(L("policy query at which the alarm is checked"))
a.xaxis.set_label_coords(.36, -.17)
a.set_ylabel("AUROC")
a.grid(axis="y", color=GRID, lw=.6), a.set_axisbelow(True)
save(fig, "time")

# 4. mechanism: agreement and division of labour
g0, ge = X["mech"]["A0"], X["mech"]["efficient"]
cnt = lambda c: 0 if c == "none" else c.count("+") + 1
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.0), gridspec_kw=dict(width_ratios=(1, 1.05), wspace=.22))
shade = ["#e9e9e9", "#c3dcf6", "#7fb4ec", "#257de0"]
for i, (lab, k, w) in enumerate((("Failed episodes", 0, 1), ("Successful episodes", 2, 3))):
    left = 0
    tot = sum(v[k] for v in g0["alarms"].values())
    for n in range(4):
        sh = 100 * sum(v[k] for c, v in g0["alarms"].items() if cnt(c) == n) / tot
        a.barh(-i, sh, left=left, height=.52, color=shade[n], edgecolor="white", lw=1.4)
        if sh >= 5:
            a.text(left + sh / 2, -i, f"{sh:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if n == 3 else INK)
        left += sh
a.set_yticks([0, -1], [L("Failed\nepisodes"), L("Successful\nepisodes")])
a.set_xlim(0, 100), a.set_ylim(-1.45, .45)
a.set_xticks([])
for s in ("bottom", "left"):
    a.spines[s].set_visible(False)
a.legend(handles=[Patch(color=shade[n], label=L(t)) for n, t in enumerate(("no signal", "1 signal", "2 signals", "all 3 signals"))], loc="upper center",
         bbox_to_anchor=(.45, .02), ncol=4, frameon=False, fontsize=6.8, handlelength=1, columnspacing=1, title=L("number of single signals that raise an alarm"), title_fontsize=6.8)
a.set_title(L("(a) Signals agree mostly on failures"), loc="left", fontsize=8, fontweight="bold")
KIND = {"drop": "Dropped object", "collision": "Hit another object", "grasp_fail": "Failed grasp", "timeout_stall": "Stalled", "placement": "Bad placement"}
KIND = {k: L(v) for k, v in KIND.items()}
COMMON = ("A0", "1 step", "caching", "5 bit", "128 px", "48 px")
SWAP = {m: [float(np.mean([D[k]["H"][D[k]["T"]]["row"][q][m][0] for q in COMMON])) for k in ("explore", A.main)] for m in ("V", "V2", "I", "P", "WG1")}
for m in ("V", "V2", "I", "P", "WG1"):
    b.plot([0, 1], SWAP[m], "-", marker=MARK[m], color=COL[m], lw=2.2 if m == "WG1" else 1.6, ms=6, mec="white", mew=.7, zorder=3 if m == "WG1" else 2)
for side in (0, 1):
    y = -1
    for m in sorted(SWAP, key=lambda m: SWAP[m][side]):
        y = max(SWAP[m][side], y + .021)
        b.text(-.07 if side == 0 else 1.07, y, f"{NAME[m]} {SWAP[m][0]:.2f}" if side == 0 else f"{SWAP[m][1]:.2f} {NAME[m]}", ha="right" if side == 0 else "left", va="center", fontsize=6.8, fontweight="bold" if m == "WG1" else "normal")
b.set_xlim(-.95, 1.95), b.set_ylim(.62, .89)
b.set_xticks([0, 1], [L("exploration"), L("confirmation")]), b.set_yticks([])
b.spines["left"].set_visible(False)
b.set_title(L("(b) The best single signal changes (AUROC)"), loc="left", fontsize=8, fontweight="bold", x=-.12)
save(fig, "why")

# 5. practical lessons, one panel each
fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.95), gridspec_kw=dict(wspace=.56, width_ratios=(1.1, 1, 1.4, .8)))
r0 = R["row"]["A0"]
a = ax[0]
for i, m in enumerate(("WG1", "V2", "V")):
    old, new = FACTS["finished_auroc_" + A.main][m], r0[m][0]
    a.plot([new, old], [-i, -i], color=GRID, lw=2.4, zorder=1)
    a.plot(old, -i, "o", color="white", mec=INK, mew=1.1, ms=5.5)
    a.plot(new, -i, "o", color=INK, ms=5.5)
    a.text(new - .028, -i, f"{new:.2f}", ha="right", va="center", fontsize=6.6)
    a.text(old + .028, -i, f"{old:.2f}", ha="left", va="center", fontsize=6.6)
a.set_yticks([0, -1, -2], [NAME[m] for m in ("WG1", "V2", "V")], fontsize=6.6)
a.set_xlim(.62, 1.08), a.set_ylim(-2.5, .5), a.set_xticks([.7, .8, .9, 1.0])
a.set_xlabel("AUROC")
a.legend(handles=[Line2D([], [], marker="o", color="none", mfc=INK, mec=INK, ms=4.5, label=L("only running episodes")),
                  Line2D([], [], marker="o", color="none", mfc="white", mec=INK, ms=4.5, label=L("finished ones included"))],
         loc="upper center", bbox_to_anchor=(.3, -.34), ncol=1, frameon=False, fontsize=6.4, handletextpad=.1, labelspacing=.2)
a.grid(axis="x", color=GRID, lw=.6), a.spines["left"].set_visible(False)
a = ax[1]
fl = FACTS["flips_conf"]
for i, k in enumerate(("A0 noise 2", "1 step", "caching", "128 px", "5 bit", "48 px")):
    a.barh(-i, fl[k], height=.62, color=COL["WG1"] if i == 0 else "#c9c9c9")
    a.text(fl[k] + .8, -i, f"{fl[k]:.0f}%" if fl[k] % 1 == 0 else f"{fl[k]:.1f}%", va="center", fontsize=6.6, fontweight="bold" if i == 0 else "normal")
a.set_yticks([-i for i in range(6)], [L(t) for t in ("noise only", "1 step ", "caching ", "128 px ", "5 bit ", "48 px ")], fontsize=6.6)
a.get_yticklabels()[0].set_fontweight("bold")
a.set_xlim(0, 34), a.set_xticks([0, 10, 20, 30])
a.set_xlabel(L("outcomes changed (%)"))
a.spines["left"].set_visible(False)
a = ax[2]
xs = [0, 1, 2]
for m in ("P", "I", "V2"):
    v = FACTS["registered_false_alarms"][m]
    a.plot(xs, v, "-", marker=MARK[m], color=COL[m], lw=1.8, ms=5.5, mec="white", mew=.6)
    a.annotate(NAME[m], (2, v[-1]), xytext=(5, 0), textcoords="offset points", fontsize=6.6, va="center")
a.set_xticks(xs, [L("full"), "128", "48"], fontsize=6.6)
a.set_xlim(-.2, 3.9), a.set_ylim(0, None)
a.set_ylabel(L("false alarms (%)"), labelpad=1)
a.set_xlabel(L("image size (pixels)"))
a.xaxis.set_label_coords(.28, -.15)
a.grid(axis="y", color=GRID, lw=.6)
a = ax[3]
fx = FACTS["latency_fixed"]
for i, k in enumerate(("A0", "1 step")):
    t = FACTS["latency"][k]
    a.bar(i, fx, width=.74, color="#c9c9c9")
    a.bar(i, t - fx, bottom=fx, width=.74, color=COL["WG1"], edgecolor="white", lw=1)
    a.text(i, t + .05, f"{t:.2f} s", ha="center", fontsize=7.2, fontweight="bold")
a.text(0, fx / 2, L("rest"), ha="center", va="center", fontsize=6.6)
a.text(0, (FACTS["latency"]["A0"] + fx) / 2, L("denoise"), ha="center", va="center", fontsize=6, color="white")
a.set_xticks([0, 1], [L("5 steps"), L("1 step")], fontsize=6.6)
a.set_ylim(0, 2.3), a.set_yticks([0, 1, 2]), a.set_xlim(-.45, 1.45)
a.set_xlabel(L("seconds per query"))
for x, t in zip(ax, ("(a) Finished episodes|inflate scores", "(b) Noise alone changes|1 in 8 outcomes", "(c) The probe drifts|with resolution", "(d) Fewer steps|save 36%")):
    x.set_title(L(t.replace("|", "\n")), loc="left", fontsize=7.2, fontweight="bold")
    x.set_axisbelow(True)
save(fig, "lessons")

# -------------------------------------------------------------------------------------------------------------- macros
N = {}
best = max(SINGLE, key=lambda m: MAT[m])
beste = max(SINGLE, key=lambda m: MATE[m])
sg = lambda v, k=3: ("+" if v >= 0 else "-") + f"{abs(v):.{k}f}"
ci = lambda t, k=3: f"{sg(t[0], k)} [{sg(t[1], k)}, {sg(t[2], k)}]"
for m, q in (("V", "Value"), ("V2", "Rise"), ("I", "Imag"), ("P", "Probe"), ("WG1", "Guard")):
    N["Auroc" + q], N["Cov" + q], N["Det" + q], N["Mat" + q] = f"{AU[m]:.3f}", pct(COV[m]), pct(DET[m]), pct(MAT[m])
    N["FA" + q], N["MatEff" + q] = pct(1 - COV[m]), pct(MATE[m])
    N["AurocEff" + q] = f"{AUE[m]:.3f}"
N["BestSingle"], N["BestSingleName"] = pct(MAT[best]), NAME_EN[best].lower()
N["BestSingleNameZh"] = NAME[best]
N["BestSingleEff"] = pct(MATE[beste])
N["MoreFailures"] = f"{100 * (MAT['WG1'] / MAT[best] - 1):.0f}%"
N["MatMin"], N["MatMax"] = pct(min(R["matched"][s]["WG1"] for s in SETS)), pct(max(R["matched"][s]["WG1"] for s in SETS))
for grp, q in (("all", ""), ("eff", "Eff")):
    ds = [R["diff"][(grp, "WG1", s)] for s in SINGLE]
    N["GainMin" + q], N["GainMax" + q] = (f"{f(d['auroc'][0] for d in ds):.2f}" for f in (min, max))
    N["LowestCI" + q] = f"{min(d['auroc'][1] for d in ds):.3f}"
    N["AurocWin" + q] = "yes" if all(d["auroc"][1] > 0 for d in ds) else "NO"
    N["MatchWin" + q] = "yes" if all(d["matched"][1] > 0 for d in ds) else "NO"
N["DetVsProbe"] = "{} [{}, {}]".format(*(sg(100 * z, 0) for z in R["diff"][("all", "WG1", "P")]["det"]))
N["NSettings"], N["Tq"] = str(len(SETS)), str(T)
N["FitS"], N["FitF"] = map(str, R["fit"])
al = g0["alarms"]
one = [c for c in al if cnt(c) == 1]
N["OnlyOneFail"] = f"{sum(al[c][0] for c in one)}%"
N["TwoPlusFail"], N["TwoPlusSucc"] = (f"{sum(v[k] for c, v in al.items() if cnt(c) >= 2)}%" for k in (0, 2))
N["AnyAlarmSucc"] = f"{sum(v[2] for c, v in al.items() if c != 'none')}%"
N["GuardAlarmSucc"] = pct(1 - R["row"]["A0"]["WG1"][1])
N["DIndep"], N["DObs"] = (f"{q:.2f}" for q in g0["d"])
N["DIndepEff"], N["DObsEff"] = (f"{q:.2f}" for q in ge["d"])
N["MaxCorr"] = f"{max(abs(q) for g in (g0, ge) for t in g['corr'].values() for q in t):.2f}"
for g, q in ((g0, ""), (ge, "Eff")):
    for v, k in zip(g["ablate"], ("AblAll", "AblNoRise", "AblNoImag", "AblNoProbe")):
        N[k + q] = f"{v:.3f}"
for k in KIND:
    if k in ge["types"]:
        n = k.replace("_", "").title()
        N["Imag" + n], N["Probe" + n] = (f"{ge['types'][k][1][m]}%" for m in ("I", "P"))
H8 = X["H"][min(X["H"])]
N["EarlyQ"] = str(min(X["H"]))
N["EarlyGuard"], N["EarlyImag"], N["EarlyProbe"] = (f"{mean(lambda s: H8['row'][s][m][0]):.3f}" for m in ("WG1", "I", "P"))
N["EarlyVsImag"] = ci(H8["diff"][("all", "WG1", "I")]["auroc"])
for s_, q in (("A0", "Orig"), ("128 px", "Mid"), ("48 px", "Low")):
    N["ProbeFA" + q], N["RiseFA" + q], N["ImagFA" + q], N["GuardFA" + q] = (pct(1 - R["row"][s_][m][1]) for m in ("P", "V2", "I", "WG1"))
N["GuardAurocOrig"], N["BestAurocOrig"] = f"{R['row']['A0']['WG1'][0]:.3f}", f"{max(R['row']['A0'][m][0] for m in SINGLE):.3f}"
if "conf200" in D:
    Y = D["conf200"]["H"][T]
    ysets = [q for q in SETS if q in Y["row"]]
    for m, q in (("V", "Value"), ("V2", "Rise"), ("I", "Imag"), ("P", "Probe"), ("WG1", "Guard")):
        N["AllMat" + q] = pct(np.mean([Y["matched"][z][m] for z in ysets]))
        N["AllAuroc" + q] = f"{np.mean([Y['row'][z][m][0] for z in ysets]):.3f}"
    for g_, q in (("all", ""), ("eff", "Eff")):
        N["AllRiseGain" + q] = ci(Y["diff"][(g_, "WG1", "V2")]["auroc"])
        N["AllRiseMat" + q] = "{} [{}, {}]".format(*(sg(100 * z, 0) for z in Y["diff"][(g_, "WG1", "V2")]["matched"]))
        N["RiseGain" + q] = ci(R["diff"][(g_, "WG1", "V2")]["auroc"])
        N["RiseMat" + q] = "{} [{}, {}]".format(*(sg(100 * z, 0) for z in R["diff"][(g_, "WG1", "V2")]["matched"]))
    N["AllBest"] = pct(max(np.mean([Y["matched"][z][m] for z in ysets]) for m in SINGLE))
for m, q in (("V", "Value"), ("V2", "Rise"), ("I", "Imag"), ("P", "Probe"), ("WG1", "Guard")):
    N["SwapExp" + q], N["SwapConf" + q] = f"{SWAP[m][0]:.2f}", f"{SWAP[m][1]:.2f}"
N["EarlyRise"] = f"{mean(lambda s: H8['row'][s]['V2'][0]):.3f}"
N["EarlyVsRise"] = ci(H8["diff"][("all", "WG1", "V2")]["auroc"])
mid = sorted(X["H"])[1]
N["MidQ"], N["MidVsRise"] = str(mid), ci(X["H"][mid]["diff"][("all", "WG1", "V2")]["auroc"])
ov = [X["over"][s] for s in SETS if s in X["over"]]
N["OverMin"], N["OverMax"] = f"{min(ov)}%", f"{max(ov)}%"
N["PredHeld"] = str(sum(p[1] == "HOLDS" for g in X["pred"].values() for p in g))
N["PredAll"] = str(sum(p[1] in ("HOLDS", "fails") for g in X["pred"].values() for p in g))
tex = lambda s: s.replace("%", r"\%")
(P / f"numbers{SFX}.tex").write_text("% written by build.py, do not edit\n" + "".join(f"\\newcommand{{\\n{k}}}{{{tex(v)}}}\n" for k, v in N.items()))

# -------------------------------------------------------------------------------------------------------------- tables
def result_table(o, note):
    r = o["H"][o["T"]]
    ss = [s for s in ("A0", "A0 noise 2", "1 step", "3 steps", "caching", "5 bit", "128 px", "48 px") if s in r["row"]]
    out = [r"\begin{tabular}{@{}l@{\hspace{6pt}}r@{\hspace{8pt}}ccccc@{\hspace{10pt}}ccccc@{}}", r"\toprule",
           r"& & \multicolumn{5}{c}{\textbf{AUROC}} & \multicolumn{5}{c@{}}{\textbf{" + L(r"Failures caught at 10\% false alarms (\%)") + r"}}\\",
           r"\cmidrule(r{10pt}){3-7}\cmidrule{8-12}",
           L(r"Setting & succ./fail.") + 2 * L(r" & Value & Rise & Imag. & Probe & \textbf{Guard}") + r"\\", r"\midrule"]
    MS = ("V", "V2", "I", "P", "WG1")
    def cells(v, f):
        k = max(MS, key=lambda m: round(v[m], 4))
        return " & ".join((r"\textbf{%s}" if round(v[m], 4) == round(v[k], 4) else "%s") % f(v[m]) for m in MS)
    for s in ss:
        au = {m: r["row"][s][m][0] for m in MS}
        out.append(f"{SHOW[s]} & {r['row'][s]['n'][0]}/{r['row'][s]['n'][1]} & " + cells(au, lambda v: f"{v:.3f}") + " & " + cells(r["matched"][s], lambda v: f"{100 * v:.0f}") + r"\\")
    av = {m: float(np.mean([r["row"][s][m][0] for s in ss])) for m in MS}
    am = {m: float(np.mean([r["matched"][s][m] for s in ss])) for m in MS}
    out += [r"\midrule", r"\textit{" + L("Average") + "} & & " + cells(av, lambda v: f"{v:.3f}") + " & " + cells(am, lambda v: f"{100 * v:.0f}") + r"\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


(P / f"tab_main{SFX}.tex").write_text(result_table(X, ""))
(P / f"tab_explore{SFX}.tex").write_text(result_table(D["explore"], ""))
if "conf200" in D:
    (P / f"tab_all{SFX}.tex").write_text(result_table(D["conf200"], ""))
pend = r"\pending{}"
fa = FACTS
rows = [("A0", "Original policy, 5 denoising steps", "--"), ("A0 noise 2", "nothing but the random sampling noise", "no"), ("1 step", "1 denoising step instead of 5", "yes"), ("3 steps", "3 denoising steps instead of 5", "yes"),
        ("caching", "21 of 28 blocks reuse earlier results on 2 of 5 steps", "yes"), ("5 bit", "weights rounded to 5 bits (simulated)", "no"),
        ("128 px", "camera images shrunk to 128 px, scaled back up", "no"), ("48 px", "camera images shrunk to 48 px, scaled back up", "no")]
t_ = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
      L(r"Setting & What we change & \shortstack{less\\compute} & \shortstack{seconds\\per query} & \shortstack{success change,\\exploration} & \shortstack{success change,\\confirmation}") + r"\\", r"\midrule"]
for k, w, c in rows:
    if k == "1 step":
        t_.append(r"\multicolumn{6}{@{}l}{\textit{" + L("Efficient inference methods") + r"}}\\")
    if k == "128 px":
        t_.append(r"\multicolumn{6}{@{}l}{\textit{" + L("Degraded input") + r"}}\\")
    lat = fa["latency"].get(k)
    sc = fa["success_conf"].get(k)
    a0 = fa["success_conf"]["A0"]
    n_ = L("not run")
    conf_ = n_ if k == "3 steps" else pend if sc is None else f"{100 * sc:.1f}\\%" if k == "A0" else (f"${100 * (sc - a0):+.1f}$ " + r"{\scriptsize$[%+.1f, %+.1f]$}" % tuple(fa["ci_conf"][k]))
    expl = "64.3\\%" if k == "A0" else L("not run") if k == "A0 noise 2" else f"${fa['gap_explore'][k]:+.1f}$"
    t_.append(f"{SHOW[k]} & {L(w)} & {c if c == '--' else L(c)} & " + (L("not measured") if k == "3 steps" else pend if lat is None else f"{lat:.2f}") + f" & {expl} & {conf_}" + r"\\")
(P / f"tab_settings{SFX}.tex").write_text("\n".join(t_ + [r"\bottomrule", r"\end{tabular}"]))
b_ = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", L(r"WAM-Guard minus & AUROC & \shortstack{caught at\\10\% false alarms} & \shortstack{caught at the\\inherited alarm level}") + r"\\", r"\midrule"]
for grp, t in (("all", "All settings"), ("eff", "Efficient methods only")):
    b_.append(r"\multicolumn{4}{@{}l}{\textit{%s}}\\" % L(t))
    for s in SINGLE:
        d = R["diff"][(grp, "WG1", s)]
        c = lambda q, k: (r"$%s$ {\scriptsize$[%s, %s]$}" % tuple(sg(z, k).replace("0.", ".", 1) for z in q))
        c2 = lambda q: (r"$%s$ {\scriptsize$[%s, %s]$}" % tuple(sg(100 * z, 0) for z in q))
        b_.append(f"\\quad {NAME[s]} & {c(d['auroc'], 3)} & {c2(d['matched'])} & {c2(d['det'])}" + r"\\")
(P / f"tab_diff{SFX}.tex").write_text("\n".join(b_ + [r"\bottomrule", r"\end{tabular}"]))
print({k: N[k] for k in ("MatGuard", "BestSingle", "BestSingleName", "MoreFailures", "AurocGuard", "AurocWin", "MatchWin", "AurocWinEff", "MatchWinEff", "PredHeld", "PredAll")})
