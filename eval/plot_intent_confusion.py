"""Confusion-matrix heatmaps for the report, read from the saved eval/results/intent_<set>_<clf>_<tag>.txt files.

Run:  python -m eval.plot_intent_confusion [--tag final]
Writes eval/results/figures/intent_confusion_<set>_<tag>.png (rules | embedding | hybrid side by side).
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def read(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    acc = float(re.search(r"accuracy = ([\d.]+)", lines[1]).group(1))
    i = next(k for k, l in enumerate(lines) if l.startswith("confusion matrix")) + 1
    cols = lines[i].split()
    rows, M = [], []
    for l in lines[i + 1:]:
        if not l.strip():
            break
        parts = l.split()
        rows.append(parts[0]); M.append([int(v) for v in parts[1:]])
    return acc, rows, cols, np.array(M)


def main(tag):
    out = os.path.join(RES, "figures"); os.makedirs(out, exist_ok=True)
    for s in ["intent_labelled", "intent_heldout"]:
        clfs = [c for c in ["rules", "embedding", "hybrid"] if os.path.exists(os.path.join(RES, f"intent_{s}_{c}_{tag}.txt"))]
        if not clfs:
            continue
        fig, axes = plt.subplots(1, len(clfs), figsize=(5.2 * len(clfs), 4.6), squeeze=False)
        for ax, c in zip(axes[0], clfs):
            acc, rows, cols, M = read(os.path.join(RES, f"intent_{s}_{c}_{tag}.txt"))
            ax.imshow(M, cmap="Blues", vmin=0, vmax=max(M.max(), 1))
            ax.set_xticks(range(len(cols)), cols, rotation=60, fontsize=8); ax.set_yticks(range(len(rows)), rows, fontsize=8)
            for r in range(M.shape[0]):
                for k in range(M.shape[1]):
                    if M[r, k]:
                        ax.text(k, r, M[r, k], ha="center", va="center", fontsize=8,
                                color="white" if M[r, k] > M.max() / 2 else "black")
            name = "hybrid (deployed)" if c == "hybrid" else c
            ax.set_title(f"{name}: accuracy {acc:.3f}", fontsize=10)
            ax.set_xlabel("predicted (ASK = asked to rephrase)", fontsize=8); ax.set_ylabel("true intent", fontsize=8)
        n = M.sum()
        fig.suptitle(f"Intent classification, {s.replace('intent_', '')} set (n = {n})", fontsize=11)
        fig.tight_layout()
        f = os.path.join(out, f"intent_confusion_{s.replace('intent_', '')}_{tag}.png")
        fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
        print("wrote", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="final")
    main(ap.parse_args().tag)
