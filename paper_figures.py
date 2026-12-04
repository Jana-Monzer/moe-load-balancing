"""Figures and table numbers of the paper, computed from the saved runs.

Inputs (Drive): runs/<run>/final_metrics.json and train_log.json, figures/capacity.json,
figures/shift_adapt*.json and figures/shift_adapt2.json.
Outputs: figures/paper/fig_*.pdf with PNG previews.

Colab: import paper_figures; paper_figures.make_all(RUNS_DIR, f'{ROOT}/figures')
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# Style
_fonts = glob.glob("/usr/share/fonts/truetype/liberation/LiberationSerif-*.ttf")
for f in _fonts:
    fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Liberation Serif" if _fonts else "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.1, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
COL = 3.45
DOMAINS = ["code", "math", "science", "general"]

# one colour per method, used in every figure
C = {"none": "#7a7a7a", "aux001": "#f2a65a", "aux01": "#d1495b", "aux1": "#6a4c93",
     "auxseq": "#8c5e3c", "lfsign": "#1b7f9e", "lfsign01": "#79c3d9", "lfprop": "#3c9d5d"}
LAB = {"none": "No balancing", "aux001": r"Penalty $\alpha$=0.001", "aux01": r"Penalty $\alpha$=0.01",
       "aux1": r"Penalty $\alpha$=0.1", "auxseq": r"Penalty per-seq. $\alpha$=0.01",
       "lfsign": "Loss-free sign $u$=0.001", "lfsign01": "Loss-free sign $u$=0.01",
       "lfprop": "Loss-free prop. $u$=0.001", "auxsig": r"Penalty $\alpha$=0.01, sigmoid",
       "lfsig": "Loss-free sign $u$=0.001, sigmoid"}
ORDER = ["none", "aux001", "aux01", "aux1", "auxseq", "lfsign", "lfsign01", "lfprop", "auxsig", "lfsig"]

# labels written by moe_lab.capacity_experiment / adapt_experiment -> short keys
CAP_KEYS = {"No balancing": "none", "Aux loss α=0.01": "aux01", "Aux loss α=0.1": "aux1",
            "Aux loss per-seq α=0.01": "auxseq", "Loss-free sign u=0.001": "lfsign",
            "Loss-free prop u=0.001": "lfprop", "Loss-free sign + adapting at inference (u=0.01)": "adapt"}
PHASES = [("balanced", "Mixed"), ("math-heavy", "85% math"), ("code-heavy", "85% code")]


def method_key(cfg):
    """Short key for a run, from its saved config."""
    b, sig = cfg["balance"], cfg.get("gate") == "sigmoid"
    if b == "none":
        return "none"
    if b == "aux":
        return "auxsig" if sig else {0.001: "aux001", 0.01: "aux01", 0.1: "aux1"}[round(cfg["alpha"], 4)]
    if b == "aux_seq":
        return "auxseq"
    if b == "lossfree_sign":
        return "lfsig" if sig else {0.001: "lfsign", 0.01: "lfsign01"}[round(cfg["bias_u"], 4)]
    return "lfprop"


# Load everything from the run folders
def load(runs_dir, fig_dir):
    runs = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "final_metrics.json"))):
        f = json.load(open(p))
        log = json.load(open(os.path.join(os.path.dirname(p), "train_log.json")))["log"]
        runs.setdefault(method_key(f["cfg"]), {})[f["cfg"]["seed"]] = {"final": f, "log": log}
    J = lambda name: json.load(open(os.path.join(fig_dir, name)))
    cap = {CAP_KEYS.get(k, k): v for k, v in J("capacity.json").items()}
    ad = J("shift_adapt.json"); ad_loss = J("shift_adapt_loss.json"); ad_drop = J("shift_adapt_drop.json")
    rename = lambda d: {("frozen" if k.startswith("frozen") else k.split(", ")[-1]): v
                        for k, v in d.items() if not k.startswith("_")}
    return runs, cap, rename(ad), rename(ad_loss), rename(ad_drop)


def stats(runs):
    """Mean and std over seeds of every number in Table I."""
    out = {}
    for k in ORDER:
        if k not in runs:
            continue
        rs = list(runs[k].values())
        m = lambda fn: (float(np.mean([fn(r) for r in rs])), float(np.std([fn(r) for r in rs])))
        tail = lambda r: np.mean([x["maxvio_batch"] for x in r["log"][int(0.8 * len(r["log"])):]])
        out[k] = {"n": len(rs),
                  "val": m(lambda r: r["final"]["val_loss_avg"]),
                  "batch": m(tail),
                  "glob": m(lambda r: r["final"]["maxvio_global"]),
                  "dead": m(lambda r: r["final"]["dead_expert_frac"]),
                  "mi": m(lambda r: r["final"]["spec_mi_norm"]),
                  "peak": m(lambda r: max(w["maxvio"] for w in r["final"]["shift_frozen"])),
                  **{d: m(lambda r, d=d: r["final"]["val_loss"][d]) for d in DOMAINS}}
    return out


# Figures
def fig_training(runs, out):
    """(a) Batch MaxVio during training, seed 0. (b) Load and bias of the most overloaded expert,
    first MoE layer of the loss-free run."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 3.55), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.55})
    for k in ["none", "aux001", "aux01", "aux1", "auxseq", "lfsign"]:
        log = runs[k][0]["log"]
        s = np.array([x["step"] for x in log]); mv = np.array([x["maxvio_batch"] for x in log])
        sm = np.convolve(np.pad(mv, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        a.plot(s, sm, color=C[k], lw=1.5 if k == "lfsign" else 1.0, label=LAB[k], zorder=3 if k == "lfsign" else 2)
    a.set_yscale("log"); a.set_xlim(0, 3000); a.set_ylim(0.08, 3.2)
    a.set_xlabel("Training step"); a.set_ylabel("Batch MaxVio")
    a.set_yticks([0.1, 0.3, 1, 3]); a.set_yticklabels(["0.1", "0.3", "1", "3"])
    a.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.36), handlelength=1.6, columnspacing=1.0)
    a.set_title("(a)", loc="left", x=-0.13, y=0.98, fontweight="bold")

    log = [x for x in runs["lfsign"][0]["log"] if x["step"] <= 1000]
    s = np.array([x["step"] for x in log])
    load = np.array([x["load_layer0"] for x in log]); bias = np.array([x["bias_layer0"] for x in log])
    ratio = load / load.mean(1, keepdims=True)
    e = int(np.argmax(ratio[s <= 300].max(0)))
    for j in range(ratio.shape[1]):
        if j != e:
            b.plot(s, ratio[:, j], color="#c9c9c9", lw=0.7)
    b.plot(s, ratio[:, e], color=C["aux01"], lw=1.4, label=f"Expert {e} load / fair share")
    b.axhline(1, color="k", lw=0.5, ls=":")
    b.set_xlim(0, 1000); b.set_ylim(0, 3.0)
    b.set_xlabel("Training step"); b.set_ylabel("Load / fair share")
    b2 = b.twinx(); b2.spines["right"].set_visible(True)
    b2.plot(s, bias[:, e], color=C["lfsign"], lw=1.2, ls="--", label=f"Expert {e} bias $b_{e}$")
    b2.set_ylabel(f"Bias $b_{e}$", color=C["lfsign"]); b2.tick_params(axis="y", colors=C["lfsign"])
    b2.set_ylim(-0.1, 0.1)
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right")
    b.set_title("(b)", loc="left", x=-0.13, y=0.98, fontweight="bold")
    _save(fig, out, "fig_training")
    i = int(np.argmax(ratio[:, e]))
    print(f"[fig_training] expert {e}: peak load {ratio[i, e]:.2f}x at step {s[i]}; "
          f"biases at step {s[-1]} range {bias[-1].min():.3f} to {bias[-1].max():.3f}")


def fig_tradeoff(S, out):
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    offs = {"none": (-6, 6, "right"), "aux001": (6, 4, "left"), "aux01": (6, -9, "left"), "aux1": (-6, 3, "right"),
            "auxseq": (6, 0, "left"), "lfsign01": (6, 4, "left")}
    for k in ["none", "aux001", "aux01", "aux1", "auxseq", "lfsign", "lfsign01", "lfprop"]:
        (x, xe), (y, ye) = S[k]["glob"], S[k]["mi"]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", ms=4.2, color=C[k], ecolor=C[k], elinewidth=0.8, capsize=1.6,
                    mec="white", mew=0.5, zorder=3)
        if k in ("lfsign", "lfprop"):
            ax.annotate(LAB[k], (x, y), xytext=(0.0085, 0.236 if k == "lfsign" else 0.152), textcoords="data",
                        fontsize=6.3, ha="left", va="center", color="#222",
                        arrowprops=dict(arrowstyle="-", color="#999", lw=0.5, shrinkA=1, shrinkB=3))
        else:
            dx, dy, ha = offs[k]
            ax.annotate(LAB[k], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, ha=ha,
                        va="center", color="#222")
    for k, mk, col in [("auxsig", "s", C["aux01"]), ("lfsig", "D", C["lfsign"])]:
        if k in S:
            ax.plot(S[k]["glob"][0], S[k]["mi"][0], mk, ms=3.6, mfc="white", mec=col, mew=0.9, zorder=3)
    ax.plot([], [], "s", ms=3.6, mfc="white", mec="#555", mew=0.9, label="Sigmoid gating, 1 seed (hollow)")
    ax.set_xscale("log"); ax.set_xlim(0.0075, 4.0); ax.set_ylim(-0.012, 0.25)
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1, 3]); ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
    ax.set_xlabel("Global MaxVio (log scale; lower is more balanced)")
    ax.set_ylabel("Specialization (normalized MI)")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    _save(fig, out, "fig_tradeoff")


def fig_heatmaps(runs, out, layer=1):
    """Routing share per domain and expert, second MoE layer, seed 0."""
    fig, axs = plt.subplots(1, 3, figsize=(COL, 1.42), sharey=True)
    for ax, k, t in zip(axs, ["none", "aux1", "lfsign"],
                        ["No balancing", r"Penalty $\alpha$=0.1", "Loss-free, $u$=0.001"]):
        f = runs[k][0]["final"]
        M = np.array(f["domain_expert_counts"][layer]); M = M / M.sum(1, keepdims=True)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.5, aspect="auto")
        ax.set_title(f"{t}\nMI = {f['spec_mi_norm_per_layer'][layer]:.3f}", fontsize=6.8, pad=3)
        ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([str(i) for i in range(M.shape[1])], fontsize=5.8)
        ax.tick_params(length=1.5, pad=1.5); ax.set_xlabel("Expert", fontsize=6.8, labelpad=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].set_yticks(range(4)); axs[0].set_yticklabels(DOMAINS, fontsize=6.3)
    cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=5.8, length=1.5); cb.outline.set_visible(False)
    cb.set_label("Share of domain's slots", fontsize=6.3)
    _save(fig, out, "fig_heatmaps")


def fig_shift(cap, out):
    """MaxVio of frozen models per phase of the shift stream."""
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    keys = ["none", "aux01", "aux1", "auxseq", "lfsign", "lfprop"]
    w = 0.13
    for i, k in enumerate(keys):
        ax.bar(np.arange(3) + (i - 2.5) * w, [cap[k][p]["maxvio"] for p, _ in PHASES], width=w * 0.92,
               color=C[k], label=LAB[k], zorder=2)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in PHASES])
    ax.set_ylabel("MaxVio (phase mean)"); ax.set_ylim(0, 3.05)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.5, zorder=0)
    ax.legend(ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.03), handlelength=1.0, columnspacing=0.8)
    _save(fig, out, "fig_shift")


def fig_adapt(ad, out):
    """Loss-free models on the shift stream, frozen vs. adapting bias."""
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    sty = {"frozen": ("Frozen (as deployed)", "#333333", "-", 1.3),
           "u=0.001": ("Adapting, $u$=0.001", C["lfsign01"], "-", 1.0),
           "u=0.01": ("Adapting, $u$=0.01", C["lfsign"], "-", 1.5),
           "u=0.05": ("Adapting, $u$=0.05", C["aux01"], "--", 1.0)}
    n = len(ad["frozen"]); w = n // 3
    ax.axvspan(w - 0.5, 2 * w - 0.5, color="#f3f3f3", zorder=0, lw=0)
    for k, (lab, c, ls, lw) in sty.items():
        ax.plot(np.arange(n), ad[k], color=c, ls=ls, lw=lw, label=lab, zorder=2)
    for xm, t in [(w / 2 - 0.5, "Mixed"), (1.5 * w - 0.5, "85% math"), (2.5 * w - 0.5, "85% code")]:
        ax.text(xm, 1.68, t, ha="center", fontsize=7, color="#444")
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(0, 1.8)
    ax.set_xlabel("Incoming validation batch"); ax.set_ylabel("MaxVio")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.98), handlelength=1.8, columnspacing=1.2)
    _save(fig, out, "fig_adapt")


def fig_architecture(out):
    """Diagram of the MoE layer with loss-free balancing."""
    from matplotlib.patches import FancyBboxPatch
    TEAL, ORANGE, GREY = "#1b7f9e", "#d9822b", "#333333"
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 48); ax.axis("off")
    FS = 5.9

    def box(x, y, w, h, text, ec=GREY, fc="white", ls="-", fs=FS):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    ec=ec, fc=fc, lw=0.7, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.3)

    def arrow(p, q, c=GREY, ls="-"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7, ls=ls,
                                                        mutation_scale=5, shrinkA=0, shrinkB=0))

    # input, router, softmax
    box(0, 17, 6, 8, "$x$")
    box(9.5, 15, 15, 12, "router\n$s = W_r x$")
    box(27.5, 15, 13.5, 12, "softmax\n$p$")
    arrow((6, 21), (9.5, 21)); arrow((24.5, 21), (27.5, 21))
    # selection path (blue) and gate path (orange)
    box(46, 25, 21, 11, "TopK$(p+b,\\,k)$\nwhich experts", ec=TEAL, fc="#e8f3f6")
    box(46, 5, 21, 11, "$g_i = p_i\\,/\\,\\Sigma_j\\, p_j$\nhow much", ec=ORANGE, fc="#fbf0e4")
    ax.plot([41, 43, 43], [24, 24, 30.5], color=TEAL, lw=0.7); arrow((43, 30.5), (46, 30.5), c=TEAL)
    ax.plot([41, 43, 43], [18, 18, 10.5], color=ORANGE, lw=0.7); arrow((43, 10.5), (46, 10.5), c=ORANGE)
    # experts: 8 small boxes, the 2 selected ones highlighted
    ex, ey, ew, eh, st = 71, 24, 2.7, 13, 3.5
    for i in range(8):
        on = i in (3, 6)
        ax.add_patch(FancyBboxPatch((ex + i * st, ey), ew, eh, boxstyle="round,pad=0,rounding_size=0.5",
                                    ec=TEAL if on else "#a0a0a0", fc="#e8f3f6" if on else "white", lw=0.6))
        ax.text(ex + i * st + ew / 2, ey + eh / 2, str(i), ha="center", va="center", fontsize=5.0,
                color=GREY if on else "#a0a0a0")
    mid = ex + 3.5 * st + ew / 2
    ax.text(mid, ey - 1.5, "experts $E_0$ to $E_7$, two selected", ha="center", va="top", fontsize=5.2, color="#555")
    arrow((67, 30.5), (71, 30.5), c=TEAL)
    # output
    box(77, 5, 22, 11, "$y = \\Sigma_i\\, g_i\\, E_i(x)$")
    arrow((67, 10.5), (77, 10.5), c=ORANGE)
    arrow((mid, ey - 6), (mid, 16))
    # bias update loop (dashed)
    box(33, 39.5, 34, 8.3, "$b_i \\leftarrow b_i + u\\,\\mathrm{sign}(\\bar{L} - L_i)$\nafter each step, no gradient",
        ls="--", fs=5.6)
    ax.plot([mid, mid, 67], [ey + eh, 43.65, 43.65], color=GREY, lw=0.7, ls="--")
    ax.text(mid + 1.2, 40.8, "loads $L_i$", fontsize=5.2, color="#555", va="center")
    arrow((56.5, 39.5), (56.5, 36), ls="--")
    _save(fig, out, "fig_arch")


def fig_adapt2(fig_dir, out):
    """Second shift schedule (mixed, code, science, code), frozen vs. adapting bias."""
    p = os.path.join(fig_dir, "shift_adapt2.json")
    if not os.path.exists(p):
        print("[fig_adapt2] shift_adapt2.json not found: run cell 5d first"); return
    A = json.load(open(p)); ph = A["_phases"]; n = len(A["frozen"]["maxvio"]); w = n // len(ph)
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    sty = {"frozen": ("Frozen (as deployed)", "#333333", "-", 1.3),
           "u=0.001": ("Adapting, $u$=0.001", C["lfsign01"], "-", 1.0),
           "u=0.01": ("Adapting, $u$=0.01", C["lfsign"], "-", 1.5),
           "u=0.05": ("Adapting, $u$=0.05", C["aux01"], "--", 1.0)}
    for i in (1, 3):
        ax.axvspan(i * w - 0.5, (i + 1) * w - 0.5, color="#f3f3f3", zorder=0, lw=0)
    for k, (lab, c, ls, lw) in sty.items():
        ax.plot(np.arange(n), A[k]["maxvio"], color=c, ls=ls, lw=lw, label=lab, zorder=2)
    names = {"mixed": "Mixed", "code-heavy": "85% code", "science-heavy": "85% science", "code-heavy 2": "85% code"}
    top = max(max(A[k]["maxvio"]) for k in sty) * 1.15
    for i, name in enumerate(ph):
        ax.text((i + 0.5) * w - 0.5, top * 0.93, names.get(name, name), ha="center", fontsize=7, color="#444")
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(0, top)
    ax.set_xlabel("Incoming validation batch"); ax.set_ylabel("MaxVio")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.98), handlelength=1.8, columnspacing=1.2)
    _save(fig, out, "fig_adapt2")
    print("\nSECOND SCHEDULE (cell 5d), phase means over seeds: MaxVio | dropped at 1.25x | loss")
    base = A["frozen"]["loss"]
    for k in sty:
        row = []
        for i, name in enumerate(ph):
            sl = slice(i * w, (i + 1) * w)
            dl = np.mean(A[k]["loss"][sl]) - np.mean(base[sl])
            row.append(f"{name}: {np.mean(A[k]['maxvio'][sl]):.2f} | {100 * np.mean(A[k]['drop'][sl]):4.1f}% | "
                       f"{dl:+.3f} ({100 * dl / np.mean(base[sl]):.1f}%)")
        last = slice(n - 5, n)
        print(f"  {k:8s} " + "  ||  ".join(row) + f"  ||  last 5 batches dropped {100 * np.mean(A[k]['drop'][last]):.1f}%")


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=200)
    plt.close(fig)


# Numbers of the paper's tables and of the prediction check (Eq. 5)
def print_tables(S, cap, ad, ad_loss, ad_drop, runs):
    pm = lambda v, d=3: f"{v[0]:.{d}f} ± {v[1]:.{d}f}"
    print("\nTABLE I  (mean ± std over seeds)")
    print(f"{'method':38s} {'n':>2s} {'val loss':>15s} {'batch MaxVio':>15s} {'global MaxVio':>15s} "
          f"{'dead %':>11s} {'spec. MI':>15s} {'shift peak':>13s}")
    for k in ORDER:
        if k in S:
            s = S[k]
            print(f"{LAB[k].replace('$', '').replace(chr(92) + 'alpha', 'α'):38s} {s['n']:2d} {pm(s['val']):>15s} "
                  f"{pm(s['batch']):>15s} {pm(s['glob']):>15s} {s['dead'][0] * 100:5.1f}±{s['dead'][1] * 100:4.1f} "
                  f"{pm(s['mi']):>15s} {pm(s['peak'], 2):>13s}")
    print("Per-domain validation loss (mean):")
    for k in ORDER:
        if k in S:
            print(f"  {k:9s} " + "  ".join(f"{d} {S[k][d][0]:.3f}" for d in DOMAINS))

    print("\nTABLE II  (frozen shift test; drops in % of token slots)")
    print(f"{'method':8s} {'MaxVio mix/math/code':>22s} {'drop@1.25 mix/math/code':>26s} {'code drop @1.0/1.25/1.5':>26s}")
    for k in ["none", "aux01", "aux1", "auxseq", "lfsign", "lfprop", "adapt"]:
        c = cap[k]
        mv = "/".join(f"{c[p]['maxvio']:.2f}" for p, _ in PHASES)
        dr = "/".join(f"{100 * c[p]['drop_c1.25']:.1f}" for p, _ in PHASES)
        cd = "/".join(f"{100 * c['code-heavy'][f'drop_c{x}']:.1f}" for x in ("1", "1.25", "1.5"))
        print(f"{k:8s} {mv:>22s} {dr:>26s} {cd:>26s}")

    print("\nTABLE III  (bias adaptation at inference, code-heavy phase)")
    n = len(ad["frozen"]); w = n // 3
    code = slice(2 * w, 3 * w); last5 = slice(3 * w - 5, 3 * w)
    base = np.mean(ad_loss["frozen"][code])
    for k in ["frozen", "u=0.001", "u=0.01", "u=0.05"]:
        mv = np.mean(ad[k][code]); dr = 100 * np.mean(ad_drop[k][code]); d5 = 100 * np.mean(ad_drop[k][last5])
        dl = np.mean(ad_loss[k][code]) - base
        print(f"  {k:8s} MaxVio {mv:.2f} | dropped {dr:4.1f}% | last 5 batches {d5:4.1f}% | "
              f"Δloss {dl:+.3f} ({100 * dl / base:.1f}%) | mixed-phase MaxVio {np.mean(ad[k][:w]):.2f}")

    print("\nPREDICTION CHECK (Eq. 5): expected load is linear in the domain mix")
    mixes = {"balanced": [.25, .25, .25, .25], "math-heavy": [.05, .85, .05, .05], "code-heavy": [.85, .05, .05, .05]}
    for k in ["lfsig", "lfsign"]:
        for seed, r in sorted(runs.get(k, {}).items()):
            f = r["final"]; P = np.array(f["domain_expert_counts"]); P = P / P.sum(2, keepdims=True)
            row = []
            for ph, pi in mixes.items():
                pred = np.mean([(L.max() / L.mean() - 1) for L in (np.array(pi) @ P)])
                meas = np.mean([x["maxvio"] for x in f["shift_frozen"] if x["phase"] == ph])
                row.append(f"{ph} pred {pred:.2f} / meas {meas:.2f}")
            print(f"  {k} seed {seed}: " + " | ".join(row))


def make_all(runs_dir, fig_dir, out_dir=None):
    out_dir = out_dir or os.path.join(fig_dir, "paper")
    os.makedirs(out_dir, exist_ok=True)
    runs, cap, ad, ad_loss, ad_drop = load(runs_dir, fig_dir)
    S = stats(runs)
    fig_architecture(out_dir)
    fig_training(runs, out_dir)
    fig_tradeoff(S, out_dir)
    fig_heatmaps(runs, out_dir)
    fig_shift(cap, out_dir)
    fig_adapt(ad, out_dir)
    fig_adapt2(fig_dir, out_dir)
    print_tables(S, cap, ad, ad_loss, ad_drop, runs)
    print("\npaper figures saved to", out_dir)
    return out_dir
