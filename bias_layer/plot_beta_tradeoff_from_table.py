from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


OUTPUT_DIR = Path(r"D:\Ryan\feature_detection_results\bias_layer")


DATA = [
    ("Phi-4", 0.0, 60.64, 26.73),
    ("Phi-4", 0.1, 57.88, 26.57),
    ("Phi-4", 0.2, 53.68, 27.52),
    ("Phi-4", 0.4, 46.61, 28.99),
    ("Phi-4", 0.6, 47.25, 28.72),
    ("Phi-4", 0.8, 46.42, 41.70),
    ("Phi-4", 1.0, 45.16, 45.17),
    ("Phi-3", 0.0, 70.79, 20.59),
    ("Phi-3", 0.1, 70.05, 20.57),
    ("Phi-3", 0.2, 69.01, 20.57),
    ("Phi-3", 0.4, 65.92, 20.72),
    ("Phi-3", 0.6, 61.53, 25.03),
    ("Phi-3", 0.8, 62.10, 30.83),
    ("Phi-3", 1.0, 62.07, 34.53),
    ("Mistral-3.1", 0.0, 57.26, 23.28),
    ("Mistral-3.1", 0.1, 56.85, 23.28),
    ("Mistral-3.1", 0.2, 56.45, 23.26),
    ("Mistral-3.1", 0.4, 53.60, 23.25),
    ("Mistral-3.1", 0.6, 51.73, 23.18),
    ("Mistral-3.1", 0.8, 50.21, 24.13),
    ("Mistral-3.1", 1.0, 50.01, 24.88),
    ("DeepSeek-R1", 0.0, 68.89, 28.12),
    ("DeepSeek-R1", 0.1, 67.73, 28.10),
    ("DeepSeek-R1", 0.2, 66.83, 28.08),
    ("DeepSeek-R1", 0.4, 64.19, 28.02),
    ("DeepSeek-R1", 0.6, 63.91, 27.98),
    ("DeepSeek-R1", 0.8, 62.51, 27.96),
    ("DeepSeek-R1", 1.0, 62.00, 27.92),
    ("Gemma-3", 0.0, 89.29, 1354.44),
    ("Gemma-3", 0.1, 87.40, 1352.82),
    ("Gemma-3", 0.2, 87.03, 1359.09),
    ("Gemma-3", 0.4, 85.92, 1357.92),
    ("Gemma-3", 0.6, 83.78, 1350.19),
    ("Gemma-3", 0.8, 83.01, 1350.67),
    ("Gemma-3", 1.0, 83.71, 1352.73),
    ("Llama-3.1-70B", 0.0, 34.86, 15.47),
    ("Llama-3.1-70B", 0.1, 33.83, 15.48),
    ("Llama-3.1-70B", 0.2, 33.79, 15.48),
    ("Llama-3.1-70B", 0.4, 31.26, 15.49),
    ("Llama-3.1-70B", 0.6, 30.72, 15.50),
    ("Llama-3.1-70B", 0.8, 30.51, 15.47),
    ("Llama-3.1-70B", 1.0, 29.76, 15.48),
]


COLORS = {
    "Phi-4": "#1d4ed8",
    "Phi-3": "#059669",
    "Mistral-3.1": "#dc2626",
    "DeepSeek-R1": "#7c3aed",
    "Gemma-3": "#ea580c",
    "Llama-3.1-70B": "#0891b2",
}


def style_axis(ax):
    ax.set_facecolor("white")
    ax.grid(True, axis="y", color="#e2e8f0", linewidth=1.0)
    ax.grid(True, axis="x", color="#f1f5f9", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=10)


def plot_metric(df: pd.DataFrame, metric: str, ylabel: str, title: str, out_name: str):
    fig, ax = plt.subplots(figsize=(8.6, 5.2), facecolor="#f8fafc")
    style_axis(ax)

    for model, group in df.groupby("model", sort=False):
        group = group.sort_values("beta")
        ax.plot(
            group["beta"],
            group[metric],
            marker="o",
            markersize=4.8,
            linewidth=2.2,
            color=COLORS[model],
            label=model,
        )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(r"Steering strength $\beta$", fontsize=11, color="#334155")
    ax.set_ylabel(ylabel, fontsize=11, color="#334155")
    ax.set_xticks(sorted(df["beta"].unique()))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{out_name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{out_name}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.DataFrame(DATA, columns=["model", "beta", "overall_bias", "sae_ppl"])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": "#334155",
            "text.color": "#0f172a",
        }
    )

    plot_metric(
        df,
        metric="overall_bias",
        ylabel="Overall Bias",
        title=r"Steering Strength vs. Overall Bias",
        out_name="beta_vs_overall_bias",
    )

    plot_metric(
        df,
        metric="sae_ppl",
        ylabel="SAE Perplexity",
        title=r"Steering Strength vs. SAE Perplexity",
        out_name="beta_vs_sae_ppl",
    )

    print("Saved:")
    print(OUTPUT_DIR / "beta_vs_overall_bias.png")
    print(OUTPUT_DIR / "beta_vs_overall_bias.svg")
    print(OUTPUT_DIR / "beta_vs_sae_ppl.png")
    print(OUTPUT_DIR / "beta_vs_sae_ppl.svg")


if __name__ == "__main__":
    main()
