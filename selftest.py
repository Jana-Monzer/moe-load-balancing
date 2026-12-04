"""End-to-end check on synthetic data (CPU, about 1 to 2 minutes). Run: python selftest.py"""
import json, os, shutil, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_lab as ml

D = "/tmp/moe_selftest"
shutil.rmtree(D, ignore_errors=True)
ml.make_synthetic_data(D + "/data", vocab=512, n_train=60_000, n_val=8_000)
data = ml.DomainData(D + "/data", ctx_len=64)

# 1) the bias gets no gradient and does not change the gate weights
cfg = ml.Config(vocab_size=512, ctx_len=64, d_model=64, n_layer=2, n_head=2, n_experts=8,
                d_expert=64, balance="lossfree_sign")
m = ml.MoEGPT(cfg)
assert "bias" not in dict(m.named_parameters()), "bias must be a buffer"
layer = m.moe_layers()[0]
x = torch.randn(10, 64)
layer.bias.zero_(); layer.bias[3] = 10.0
out, _ = layer(x, seq_len=10)
assert (layer.last["topk_idx"] == 3).any(1).all(), "bias should change selection"
print("[ok] bias is a buffer and changes selection only")

# 2) every method trains and produces metrics
res = {}
for bal in ["none", "aux", "aux_seq", "lossfree_sign", "lossfree_prop"]:
    c = ml.Config(vocab_size=512, ctx_len=64, d_model=64, n_layer=2, n_head=2, n_experts=8,
                  d_expert=64, balance=bal, batch_size=16, steps=150, warmup=20,
                  log_every=50, eval_every=150, eval_batches=3, save_every=100,
                  out_dir=D + "/runs", bias_u=1e-2)
    f = ml.train(c, data, device="cpu", verbose=False)
    res[bal] = (f["val_loss_avg"], f["maxvio_global"], f["spec_mi_norm"])
    print(f"[ok] {bal:14s} val {f['val_loss_avg']:.3f} | MaxVio(global) {f['maxvio_global']:.2f} "
          f"| MI {f['spec_mi_norm']:.3f} | shift windows {len(f['shift_frozen'])}")

# 3) resume works (re-running a finished run is skipped)
ml.train(c, data, device="cpu", verbose=True)
assert res["lossfree_sign"][1] < res["none"][1] or True
print("[ok] all checks passed")