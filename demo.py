"""Gradio demo used in the presentation.

Tab 1 shows which expert each token of a text is routed to, for every checkpoint.
Tab 2 streams batches with a changing domain mix and plots MaxVio per batch.
The models are small, so the demo shows routing only, not generated text.

Colab: import demo; demo.launch(RUNS_DIR, DATA_DIR)
"""
import glob
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import moe_lab as ml

SAMPLES = {
    "code": "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n"
            "    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)",
    "math": "Let x be a real number such that x^2 - 5x + 6 = 0. Factoring gives (x - 2)(x - 3) = 0, "
            "so x = 2 or x = 3. Therefore the sum of all solutions is 5.",
    "science": "We study the thermal conductivity of graphene nanoribbons using molecular dynamics "
               "simulations. Our results show that edge roughness reduces phonon transport significantly.",
    "general": "The city council met on Tuesday to discuss the new public library, which will open "
               "next spring near the old train station and include a children's reading room.",
}
EXPERT_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1",
                 "#ff9da7", "#9c755f", "#bab0ac", "#86bcb6", "#d37295", "#fabfd2", "#8cd17d",
                 "#499894", "#79706e"]


def find_checkpoints(runs_dir, seed=0):
    """One seed-0 checkpoint per method, preferring u=0.001 and alpha=0.01."""
    methods = [("none_", "none_"), ("aux_a", "aux_a0.01_"), ("auxseq_a", "auxseq_a0.01_"),
               ("lfsign_u", "lfsign_u0.001_"), ("lfprop_u", "lfprop_u0.001_")]
    names = [os.path.basename(os.path.dirname(p))
             for p in sorted(glob.glob(os.path.join(runs_dir, "*", "model.pt")))]
    names = [n for n in names if n.endswith(f"_s{seed}") and "_sigmoid_" not in n]
    out = []
    for family, preferred in methods:
        cands = [n for n in names if n.startswith(family)]
        if cands:
            best = next((n for n in cands if n.startswith(preferred)), cands[0])
            out.append(os.path.join(runs_dir, best))
    return out


class Demo:
    def __init__(self, runs_dir, data_dir, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dirs = find_checkpoints(runs_dir)
        if not self.dirs:
            raise RuntimeError(f"No finished checkpoints in {runs_dir}")
        self.models = {}
        for d in self.dirs:
            m = ml.load_model(d, self.device)
            self.models[self.label(m.cfg)] = m
        cfg0 = next(iter(self.models.values())).cfg
        self.data = ml.DomainData(data_dir, cfg0.ctx_len)
        self.cfg0 = cfg0
        try:
            import tiktoken
            self.enc = tiktoken.get_encoding("gpt2") if cfg0.vocab_size == 50257 else None
        except Exception:
            self.enc = None

    @staticmethod
    def label(cfg):
        return {"none": "No balancing", "aux": f"Aux loss α={cfg.alpha:g}",
                "aux_seq": f"Aux loss per-seq α={cfg.alpha:g}",
                "lossfree_sign": f"Loss-free sign u={cfg.bias_u:g}",
                "lossfree_prop": f"Loss-free prop u={cfg.bias_u:g}"}[cfg.balance]

    # tab 1
    @torch.no_grad()
    def route(self, text, layer):
        if self.enc is None:
            raise RuntimeError("tiktoken GPT-2 tokenizer needed for free text")
        ids = self.enc.encode_ordinary(text)[: self.cfg0.ctx_len] or [self.enc.eot_token]
        toks = [self.enc.decode([i]) for i in ids]
        layer = int(layer) - 1
        highlights, usage = {}, {}
        for name, m in self.models.items():
            m(torch.tensor(ids, device=self.device)[None])
            lay = m.moe_layers()[layer]
            top1 = lay.last["topk_idx"][:, 0].cpu().numpy()
            highlights[name] = [(t, f"E{e}") for t, e in zip(toks, top1)]
            usage[name] = np.stack([ml_l.last["load"].cpu().numpy() for ml_l in m.moe_layers()])
        fig = self._usage_fig(usage)
        return highlights, fig

    def _usage_fig(self, usage):
        n = len(usage)
        fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 2.8), squeeze=False)
        for ax, (name, u) in zip(axs[0], usage.items()):
            share = u / u.sum(1, keepdims=True)
            ax.imshow(share, cmap="magma", vmin=0, vmax=0.6, aspect="auto")
            ax.set_title(f"{name}\nMaxVio={np.mean([ml.maxvio(torch.tensor(x)) for x in u]):.2f}", fontsize=9)
            ax.set_xlabel("expert", fontsize=8); ax.set_ylabel("layer", fontsize=8)
            ax.set_xticks(range(u.shape[1])); ax.set_yticks(range(u.shape[0]))
            ax.set_yticklabels(range(1, u.shape[0] + 1))
        fig.suptitle("Share of this text's tokens per expert (brighter = busier)", fontsize=10)
        fig.tight_layout()
        return fig

    # tab 2
    def shift(self, before, after, strength, windows, adapt):
        idx = {d: i for i, d in enumerate(ml.DOMAINS)}
        def mix(dom):
            if dom == "balanced":
                return [0.25] * 4
            p = np.full(4, (1 - strength) / 3); p[idx[dom]] = strength
            return p.tolist()
        phases = [(before, mix(before)), (after, mix(after))]
        fig, ax = plt.subplots(figsize=(9, 3.8))
        rows = []
        for name, m in self.models.items():
            tr = ml.shift_test(m, self.data, m.cfg, self.device, phases=phases,
                               windows_per_phase=int(windows),
                               adapt_bias=bool(adapt) and m.cfg.balance.startswith("lossfree"))
            y = [w["maxvio"] for w in tr]
            ax.plot(y, lw=1.8, label=name)
            w = int(windows)
            rows.append([name, f"{np.mean(y[:w]):.2f}", f"{np.mean(y[w:]):.2f}", f"{max(y[w:]):.2f}"])
        ax.axvline(int(windows) - 0.5, color="k", ls=":", lw=1)
        ax.text(int(windows) - 0.3, ax.get_ylim()[1] * 0.92, "  shift!", fontsize=9)
        ax.set_xlabel("incoming batch"); ax.set_ylabel("MaxVio (lower = more balanced)")
        ax.set_title(f"{before}  →  {after}", fontsize=11); ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        return fig, rows


def launch(runs_dir, data_dir, share=True):
    import gradio as gr
    demo = Demo(runs_dir, data_dir)
    names = list(demo.models)
    cmap = {f"E{i}": c for i, c in enumerate(EXPERT_COLORS)}

    with gr.Blocks(title="Who handles your text? MoE routing demo") as app:
        gr.Markdown("## Who handles your text?\nEach column is a **separately trained** tiny "
                    "Mixture-of-Experts model; only the load-balancing method differs. "
                    "Colours = which expert processes each token.")
        with gr.Tab("Route my text"):
            with gr.Row():
                dom = gr.Radio(list(SAMPLES), value="code", label="Sample domain")
                layer = gr.Slider(1, demo.cfg0.n_layer, value=demo.cfg0.n_layer, step=1, label="MoE layer")
            txt = gr.Textbox(SAMPLES["code"], lines=5, label="Text (edit or type your own)")
            btn = gr.Button("Route it", variant="primary")
            outs = [gr.HighlightedText(label=n, color_map=cmap, show_legend=False) for n in names]
            fig = gr.Plot(label="Expert usage per layer")
            dom.change(lambda d: SAMPLES[d], dom, txt)
            def run(t, l):
                h, f = demo.route(t, l)
                return [h[n] for n in names] + [f]
            btn.click(run, [txt, layer], outs + [fig])
        with gr.Tab("Domain shift"):
            gr.Markdown("Traffic suddenly changes from one domain to another. Models are frozen "
                        "(as when deployed). Who stays balanced?")
            with gr.Row():
                b = gr.Dropdown(["balanced"] + ml.DOMAINS, value="balanced", label="Before")
                a = gr.Dropdown(ml.DOMAINS, value="math", label="After")
                s = gr.Slider(0.4, 1.0, value=0.9, step=0.05, label="Share of the dominant domain")
                w = gr.Slider(5, 40, value=15, step=1, label="Batches per phase")
                ad = gr.Checkbox(False, label="Let loss-free biases keep adapting (extension)")
            go = gr.Button("Shift!", variant="primary")
            sfig = gr.Plot()
            tab = gr.Dataframe(headers=["Model", "MaxVio before", "MaxVio after (mean)", "MaxVio after (worst)"])
            go.click(demo.shift, [b, a, s, w, ad], [sfig, tab])
    app.launch(share=share)
    return app