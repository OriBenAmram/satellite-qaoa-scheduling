"""
Roadmap 5.1 - one chart: how much of QAOA's advantage survives on real hardware.

Seed=42, 6 qubits, p=2. Three bars per panel, from ideal to real:
  exact simulator  ->  noisy simulator (FakeFez)  ->  real chip (ibm_fez)
plus a dashed line for random guessing. Shot-based bars carry their 99%
Wilson interval.

Two panels, not one: P(opt) is a few percent and P(feas) is ~80-95%, so on a
shared axis the P(opt) bars would be invisible.

Reads  results/stage3_noisy.json, results/stage3_hardware.json
Writes docs/figures/stage3_comparison.png
"""
import json
import os

import matplotlib.pyplot as plt

NOISY_PATH = os.path.join("results", "stage3_noisy.json")
HW_PATH    = os.path.join("results", "stage3_hardware.json")
OUT_PATH   = os.path.join("docs", "figures", "stage3_comparison.png")

LABELS = ["Exact\nsimulator", "Noisy\nsimulator", "Real chip\n(ibm_fez)"]
# Ordered orange -> red: lighter = more ideal, darker = more real.
# Checked with the dataviz palette validator (ordinal ramp, white background).
COLORS = ["#f4a259", "#e4572e", "#a4161a"]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"


def panel(ax, title, exact, noisy, hw, random_p, decimals):
    values = [exact, noisy["estimate"], hw["estimate"]]
    # Error bars only for shot-based values; the exact value has no uncertainty.
    lower = [0, noisy["estimate"] - noisy["wilson_low"], hw["estimate"] - hw["wilson_low"]]
    upper = [0, noisy["wilson_high"] - noisy["estimate"], hw["wilson_high"] - hw["estimate"]]

    x = range(len(values))
    ax.bar(x, [100 * v for v in values], width=0.62, color=COLORS,
           edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar([1, 2], [100 * values[1], 100 * values[2]],
                yerr=[[100 * lower[1], 100 * lower[2]], [100 * upper[1], 100 * upper[2]]],
                fmt="none", ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
    for i, v in enumerate(values):
        top = 100 * (v + upper[i])
        ax.text(i, top + ax.get_ylim()[1] * 0.02, f"{100 * v:.{decimals}f}%", ha="center",
                va="bottom", color=INK, fontsize=11)

    # Random baseline drawn ON TOP of the bars, labelled in a free margin on the right.
    ax.set_xlim(-0.5, 3.15)
    ax.plot([-0.5, 2.4], [100 * random_p] * 2, color=INK, linestyle="--", linewidth=1.3,
            zorder=4)
    ax.text(2.45, 100 * random_p, f"random\nguessing\n{100 * random_p:.1f}%", ha="left",
            va="center", color=MUTED, fontsize=9)

    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    ax.set_xticks(list(x), LABELS, color=INK, fontsize=10)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def main():
    noisy_all = json.load(open(NOISY_PATH))
    noisy = noisy_all["results"]["2"]
    hw = json.load(open(HW_PATH))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax1.set_ylim(0, 11.5)
    ax2.set_ylim(0, 115)
    panel(ax1, "Chance of measuring the BEST schedule", hw["exact"]["p_optimal"],
          noisy["noisy_p_optimal"], hw["hardware_p_optimal"], noisy_all["random"]["p_optimal"], decimals=2)
    panel(ax2, "Chance of measuring ANY valid schedule", hw["exact"]["p_feasible"],
          noisy["noisy_p_feasible"], hw["hardware_p_feasible"], noisy_all["random"]["p_feasible"],
          decimals=1)

    fig.suptitle("QAOA (p=2) on 6 qubits: from ideal simulation to a real IBM chip",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.005, "Bars on shot-based results: 99% confidence interval (4000 shots). "
             "Instance seed 42.", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, facecolor="white")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
