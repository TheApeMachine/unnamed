#!/usr/bin/env python3
"""Generate pgfplots .dat files directly from recorded JSON artifacts in runs/."""
import json
import os

os.makedirs("paper/data", exist_ok=True)

# 1. Stage 1 (20 unseen seeds): paired scatter + feature edges.
with open("runs/benchmark_multidim_sparse_seed1000_n20.json") as f:
    s1 = json.load(f)

with open("paper/data/stage1_scatter.dat", "w") as out:
    out.write("seed fqi ea fq\n")
    for row in s1["seeds"]:
        out.write(
            f"{row['seed']} "
            f"{row['fixed_quadratic_init']['test_loss']:.6f} "
            f"{row['evolving_adaptive']['test_loss']:.6f} "
            f"{row['fixed_quadratic']['test_loss']:.6f}\n"
        )

with open("paper/data/stage1_features.dat", "w") as out:
    out.write("feat fqi ea eq es\n")
    mf = s1["mean_feature_active_edges"]
    for i in range(6):
        out.write(
            f"{i} {mf['fixed_quadratic_init'][i]:.2f} "
            f"{mf['evolving_adaptive'][i]:.2f} "
            f"{mf['evolving_quadratic'][i]:.2f} "
            f"{mf['evolving_scalar'][i]:.2f}\n"
        )

# 2. Stage 3D hoisted-basis 4-way showdown on blended_4m.txt (H=64, 1.2T FLOPs).
with open("runs/stage3d_hoisted_4way_blended_4m_seed5000.json") as f:
    s3d = json.load(f)

with open("paper/data/stage3d_4way.dat", "w") as out:
    out.write("idx label bpc acc words params steps\n")
    short = {
        "fixed_2layer_true_gru": "TrueGRU",
        "fixed_2layer_scalar_mgu": "ScalarMGU",
        "fixed_2layer_quad_mgu": "QuadMGU",
        "bottom_up_adaptive_mgu": "BottomUpMGU",
    }
    ordered = sorted(s3d, key=lambda r: r["test_bpc"])
    for idx, r in enumerate(ordered):
        out.write(
            f"{idx} {short.get(r['label'], r['label'])} "
            f"{r['test_bpc']:.4f} {r['test_accuracy']*100:.1f} "
            f"{r['word_hit_rate']*100:.1f} {r['active_parameters']} {r['steps']}\n"
        )

# 3. Stage 4 token-by-token entropy trace (first 60 generated chars of Prompt 1, bottom_up_adaptive_mgu).
with open("runs/stage4_eval_9770cccab9d3.json") as f:
    s4 = json.load(f)

traces = s4["generations"][0]["token_traces"][:60]
with open("paper/data/stage4_entropy.dat", "w") as out:
    out.write("step entropy prob\n")
    for idx, tr in enumerate(traces):
        out.write(f"{idx+1} {tr['entropy']:.4f} {tr['prob']:.4f}\n")

print("Generated paper/data/*.dat successfully.")
