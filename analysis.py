"""Results table and slide figures from finished runs.

Usage (Colab): import analysis; analysis.make_all("/content/drive/MyDrive/moe_project/runs")
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

DOMAINS = ["code", "math", "science", "general"]
LABEL = {"none": "No balancing", "aux": "Aux loss (global)", "aux_seq": "Aux loss (per-seq)",
         "lossfree_sign": "Loss-free (sign)", "lossfree_prop": "Loss-free (prop.)"}


def load_runs(runs_dir):
    runs = []
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "final_metrics.json"))):
        f = json.load(open(p))
        lg = json.load(open(os.path.join(os.path.dirname(p), "train_log.json")))
        c = f["cfg"]
        hp = {"aux": f"α={c['alpha']:g}", "aux_seq": f"α={c['alpha']:g}",
              "lossfree_sign": f"u={c['bias_u']:g}", "lossfree_prop": f"u={c['bias_u']:g}"}.get(c["balance"], "")
        if c.get("gate") == "sigmoid":
            hp += " sigmoid"
        runs.append({"name": os.path.basename(os.path.dirname(p)), "method": c["balance"],
                     "hp": hp, "seed": c["seed"], "final": f, "log": lg["log"]})
    return runs


COLORS = dict(zip(LABEL, ["#888888", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]))


def group(runs):
    """Groups runs by method and hyperparameter (one run per seed)."""
    g = {}
    for r in sorted(runs, key=lambda r: (list(LABEL).index(r["method"]), r["hp"])):
        g.setdefault((r["method"], r["hp"]), []).append(r)
    return g


def summary_table(runs, path=None):
    """Mean and std over seeds. Batch MaxVio is averaged over the last 20% of training."""
    rows = []
    for (m, hp), rs in group(runs).items():
        def stat(fn):
            v = np.array([fn(r) for r in rs]); return v.mean(), v.std()
        tail = lambda r: np.mean([x["maxvio_batch"] for x in r["log"][int(0.8 * len(r["log"])):]])
        shift_peak = lambda r: max(w["maxvio"] for w in r["final"]["shift_frozen"])
        rows.append({
            "method": LABEL[m] + (f" ({hp})" if hp else ""), "seeds": len(rs),
            "val_loss": stat(lambda r: r["final"]["val_loss_avg"]),
            **{f"loss_{d}": stat(lambda r, d=d: r["final"]["val_loss"][d]) for d in DOMAINS},
            "maxvio_train": stat(tail),
            "maxvio_global": stat(lambda r: r["final"]["maxvio_global"]),
            "dead": stat(lambda r: r["final"]["dead_expert_frac"]),
            "spec_mi": stat(lambda r: r["final"]["spec_mi_norm"]),
            "shift_peak": stat(shift_peak),
        })
    order = list(LABEL.values())
    rows.sort(key=lambda r: (next(i for i, l in enumerate(order) if r["method"].startswith(l)), r["method"]))
    cols = ["val_loss"] + [f"loss_{d}" for d in DOMAINS] + ["maxvio_train", "maxvio_global", "dead", "spec_mi", "shift_peak"]
    head = "| Method | seeds | " + " | ".join(cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 2)]
    for r in rows:
        cells = [f"{r[c][0]:.3f} ± {r[c][1]:.3f}" if r["seeds"] > 1 else f"{r[c][0]:.3f}" for c in cols]
        lines.append(f"| {r['method']} | {r['seeds']} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    if path:
        open(path, "w").write(md + "\n\nmaxvio_train: batch MaxVio averaged over the last 20% of training. "
                                    "shift_peak: worst window MaxVio in the frozen domain-shift test. "
                                    "spec_mi: I(domain; expert)/H(domain), averaged over layers.\n")
    return md


def _style(ax, title, xl, yl):
    ax.set_title(title, fontsize=11); ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)


def plot_training_curves(runs, out):
    """Batch MaxVio and LM loss during training (seed 0)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for (m, hp), rs in group(runs).items():
        r = sorted(rs, key=lambda r: r["seed"])[0]
        st = [x["step"] for x in r["log"]]
        lab = LABEL[m] + (f" {hp}" if hp else "")
        axs[0].plot(st, [x["maxvio_batch"] for x in r["log"]], label=lab, lw=1.4)
        axs[1].plot(st, [x["lm_loss"] for x in r["log"]], label=lab, lw=1.4)
    _style(axs[0], "Load imbalance during training", "step", "MaxVio (batch)")
    axs[0].set_yscale("log")
    _style(axs[1], "Language-model loss", "step", "train LM loss")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


# configurations shown in the slide figures
KEY = [("none", ""), ("aux", "α=0.01"), ("aux", "α=0.1"), ("aux_seq", "α=0.01"),
       ("lossfree_sign", "u=0.001"), ("lossfree_prop", "u=0.001")]
KEY_COLORS = ["#888888", "#d62728", "#9467bd", "#ff7f0e", "#1f77b4", "#2ca02c"]


def key_label(m, hp):
    return LABEL[m] + (f" ({hp})" if hp else "")


def _key_runs(runs):
    g = group(runs)
    return [(m, hp, c, g[(m, hp)]) for (m, hp), c in zip(KEY, KEY_COLORS) if (m, hp) in g]


def plot_tradeoff(runs, out):
    """Global MaxVio vs. specialization, mean and std over seeds."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (m, hp), rs in group(runs).items():
        x = np.array([r["final"]["maxvio_global"] for r in rs])
        y = np.array([r["final"]["spec_mi_norm"] for r in rs])
        v = np.mean([r["final"]["val_loss_avg"] for r in rs])
        key = (m, hp) in KEY
        col = KEY_COLORS[KEY.index((m, hp))] if key else "#bbbbbb"
        ax.errorbar(x.mean(), y.mean(), xerr=x.std(), yerr=y.std(), fmt="o" if key else "s",
                    ms=8 if key else 5, color=col, capsize=3, mfc=col if key else "white",
                    label=f"{key_label(m, hp)}  [loss {v:.3f}]")
    _style(ax, "Balance vs. specialization (mean ± std over seeds)",
           "MaxVio, global (lower = more balanced)", "specialization I(domain; expert) / H(domain)")
    ax.set_xscale("log")
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout(); fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)


def plot_heatmaps(runs, out, layer=-1):
    """Domain-by-expert routing shares (seed 0)."""
    sel = _key_runs(runs)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6), gridspec_kw={"wspace": 0.35, "hspace": 0.55})
    for ax, (m, hp, c, rs) in zip(axs.flat, sel):
        r = sorted(rs, key=lambda r: r["seed"])[0]
        cnt = np.array(r["final"]["domain_expert_counts"])[layer]
        share = cnt / cnt.sum(1, keepdims=True)
        im = ax.imshow(share, cmap="viridis", vmin=0, vmax=0.5)
        ax.set_yticks(range(4)); ax.set_yticklabels(DOMAINS, fontsize=8)
        ax.set_xticks(range(cnt.shape[1])); ax.set_xticklabels(range(cnt.shape[1]), fontsize=7)
        mi = np.mean([x["final"]["spec_mi_norm"] for x in rs])
        ax.set_title(f"{key_label(m, hp)}\nspecialization = {mi:.2f}", fontsize=9)
        ax.set_xlabel("expert", fontsize=8)
    for ax in list(axs.flat)[len(sel):]:
        ax.axis("off")
    fig.colorbar(im, ax=axs, shrink=0.7, pad=0.02, label="share of the domain's tokens")
    fig.suptitle("Where each domain's tokens go (last MoE layer, seed 0)", fontsize=11)
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)


def _phase_marks(ax, tr):
    for i in range(1, len(tr)):
        if tr[i]["phase"] != tr[i - 1]["phase"]:
            ax.axvline(i - 0.5, color="k", ls=":", lw=1)
    names = list(dict.fromkeys(w["phase"] for w in tr))
    per = len(tr) // len(names)
    top = ax.get_ylim()[1]
    for i, nm in enumerate(names):
        ax.text(i * per + per / 2, top * 0.97, nm, ha="center", va="top", fontsize=9)


def plot_shift(runs, out):
    """MaxVio per batch on the domain-shift stream (frozen models, mean over seeds)."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    tr0 = None
    for m, hp, c, rs in _key_runs(runs):
        Y = np.array([[w["maxvio"] for w in r["final"]["shift_frozen"]] for r in rs])
        tr0 = rs[0]["final"]["shift_frozen"]
        ax.plot(Y.mean(0), color=c, lw=1.8, label=key_label(m, hp))
    _style(ax, "Balance at inference when the input domain suddenly changes (models frozen)",
           "incoming batch", "MaxVio (lower = more balanced)")
    ax.set_ylim(0, None)
    _phase_marks(ax, tr0)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout(); fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)


def plot_bias(runs, out):
    """Bias of each expert during training (first MoE layer)."""
    r = next((r for r in runs if r["method"] == "lossfree_sign"), None)
    if r is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    st = [x["step"] for x in r["log"]]
    B = np.array([x["bias_layer0"] for x in r["log"]]); L = np.array([x["load_layer0"] for x in r["log"]])
    for e in range(B.shape[1]):
        axs[0].plot(st, B[:, e], lw=1); axs[1].plot(st, L[:, e] / L[:, e].mean(), lw=1)
    _style(axs[0], "Bias b_i of each expert (layer 0)", "step", "bias")
    _style(axs[1], "Load of each expert / fair share (layer 0)", "step", "L_i / L̄")
    axs[1].axhline(1, color="k", ls=":", lw=1)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def plot_adapt(res, out):
    """Frozen vs. adapting bias on the shift stream. res: {label: MaxVio per batch}."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    cols = ["#1f77b4", "#9ecae1", "#fd8d3c", "#d62728", "#2ca02c"]
    tr = res.pop("_phases")
    for (lab, y), c in zip(res.items(), cols):
        ax.plot(y, lw=1.8 if "frozen" in lab else 1.4, color=c, label=lab)
    _style(ax, "Loss-free model (u=0.001): keep updating the bias at inference?",
           "incoming batch", "MaxVio")
    ax.set_ylim(0, None)
    _phase_marks(ax, tr)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout(); fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)


def plot_capacity(res, out, md_path=None):
    """Would-be dropped slots at capacity factor 1.25, per phase of the shift stream."""
    labs = list(res)
    phases = list(next(iter(res.values())))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.8 / len(phases)
    pcols = ["#9ecae1", "#fdae6b", "#e6550d"]
    x = np.arange(len(labs))
    for j, ph in enumerate(phases):
        v = [res[l][ph]["drop_c1.25"] * 100 for l in labs]
        b = ax.bar(x + (j - (len(phases) - 1) / 2) * w, v, w, color=pcols[j % 3], label=ph)
        for rect, val in zip(b, v):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.3, f"{val:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([l.replace(" + ", "\n+ ") for l in labs], fontsize=7.5,
                                         rotation=0)
    _style(ax, "Tokens that would be dropped with expert capacity = 1.25 × fair share",
           "", "% of token-slots dropped")
    ax.legend(title="input phase", fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)
    if md_path:
        lines = ["| Method | phase | MaxVio | drop @1.0 | drop @1.25 | drop @1.5 | LM loss |", "|---|---|---|---|---|---|---|"]
        for l in labs:
            for ph in phases:
                r = res[l][ph]
                lines.append(f"| {l} | {ph} | {r['maxvio']:.2f} | {r['drop_c1']*100:.1f}% | "
                             f"{r['drop_c1.25']*100:.1f}% | {r['drop_c1.5']*100:.1f}% | {r['loss']:.3f} |")
        open(md_path, "w").write("\n".join(lines) + "\n")


def make_all(runs_dir, out_dir=None):
    out_dir = out_dir or os.path.join(os.path.dirname(runs_dir.rstrip("/")), "figures")
    os.makedirs(out_dir, exist_ok=True)
    runs = load_runs(runs_dir)
    if not runs:
        print("no finished runs found in", runs_dir); return
    md = summary_table(runs, os.path.join(out_dir, "results_table.md"))
    plot_training_curves(runs, os.path.join(out_dir, "fig1_training.png"))
    plot_tradeoff(runs, os.path.join(out_dir, "fig2_tradeoff.png"))
    plot_heatmaps(runs, os.path.join(out_dir, "fig3_heatmaps.png"))
    plot_shift(runs, os.path.join(out_dir, "fig4_shift.png"))
    plot_bias(runs, os.path.join(out_dir, "fig5_bias.png"))
    p = os.path.join(out_dir, "shift_adapt.json")
    if os.path.exists(p):
        plot_adapt(json.load(open(p)), os.path.join(out_dir, "fig6_adapt.png"))
    p = os.path.join(out_dir, "capacity.json")
    if os.path.exists(p):
        plot_capacity(json.load(open(p)), os.path.join(out_dir, "fig7_capacity.png"),
                      os.path.join(out_dir, "capacity_table.md"))
    print(md); print("figures saved to", out_dir)
    return md