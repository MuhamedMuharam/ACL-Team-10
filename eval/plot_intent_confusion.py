"""Intent evaluation figures from the saved eval/results/intent_<set>_<clf>_<tag>.txt files.

Run:  python -m eval.plot_intent_confusion [--tag final]
Writes confusion matrices and, for the independent set, an accuracy and rephrase comparison.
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


def plot_outcomes(results, n, path, title):
    """Show the accuracy numerator and distinguish wrong predictions from abstentions."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = ("#205a78", "#bd512c", "#d3dae2")
    labels = ("Correct intent", "Wrong intent", "Asked to rephrase")
    counts = np.asarray([row[1:] for row in results])
    y = np.arange(len(results))
    left = np.zeros(len(results))
    for values, color, label in zip(counts.T, colors, labels):
        ax.barh(y, values, left=left, height=0.52, color=color, label=label)
        for i, value in enumerate(values):
            if value:
                ax.text(left[i] + value / 2, i, str(value), ha="center", va="center",
                        color="#182839" if label == "Asked to rephrase" else "white")
        left += values
    for i, correct in enumerate(counts[:, 0]):
        ax.text(n + 0.6, i, f"{correct / n:.0%}", va="center", weight="bold")
    ax.set_yticks(y, [row[0] for row in results])
    ax.invert_yaxis()
    ax.set_xlim(0, n * 1.12)
    ax.set_xlabel("Questions")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.28), ncol=3, frameon=False)
    ax.set_title(title, loc="left", pad=14)
    fig.subplots_adjust(left=0.20, bottom=0.32, right=0.97, top=0.85)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(tag):
    out = os.path.join(RES, "figures"); os.makedirs(out, exist_ok=True)
    for s in ["intent_labelled", "intent_heldout", "intent_independent"]:
        clfs = [c for c in ["rules", "embedding", "hybrid"] if os.path.exists(os.path.join(RES, f"intent_{s}_{c}_{tag}.txt"))]
        if not clfs:
            continue
        fig, axes = plt.subplots(1, len(clfs), figsize=(5.2 * len(clfs), 4.6), squeeze=False)
        outcomes = []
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
            correct = sum(M[i, cols.index(label)] for i, label in enumerate(rows))
            asked = M[:, cols.index("ASK")].sum()
            outcomes.append((name, correct, M.sum() - correct - asked, asked))
            ax.set_title(f"{name}: accuracy {acc:.3f}", fontsize=10)
            ax.set_xlabel("predicted (ASK = asked to rephrase)", fontsize=8); ax.set_ylabel("true intent", fontsize=8)
        n = M.sum()
        title = f"Intent classification, {s.replace('intent_', '')} set (n = {n})"
        if s == "intent_independent" and tag == "final50":
            title = f"Revised {n}-question evaluation including one pretested fallback example"
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        if s == "intent_independent":
            fig.subplots_adjust(bottom=0.27, top=0.84)
            fig.text(0.5, 0.05, "DP  Driver performance     CP  Constructor performance     H2H  Head-to-head     "
                     "RF  Race facts     QG  Qualifying and grid     PS  Pit stops", ha="center", fontsize=9)
            fig.text(0.5, 0.015, "SH  Season history     PROF  Driver profile     PRED  Podium prediction     "
                     "OOS  Out of scope     ASK  Rephrase", ha="center", fontsize=9)
            plot_outcomes(outcomes, n, os.path.join(out, f"intent_performance_independent_{tag}.png"), title)
        f = os.path.join(out, f"intent_confusion_{s.replace('intent_', '')}_{tag}.png")
        fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
        print("wrote", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="final")
    main(ap.parse_args().tag)
