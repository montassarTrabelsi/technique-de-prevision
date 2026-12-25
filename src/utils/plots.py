"""Plot helpers (matplotlib / seaborn) - every figure is also saved to results/figures."""
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.paths import FIGURES

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 130, "axes.titlesize": 12, "axes.labelsize": 10})


def save_fig(name, fig=None):
    FIGURES.mkdir(parents=True, exist_ok=True)
    (fig or plt.gcf()).savefig(FIGURES / f"{name}.png", bbox_inches="tight")


def rate_bar(df, by, target="class", title=None, order=None, ax=None, rot=0, color="#3b6ea5"):
    """Share of delayed journeys (class = 1) per category, with the global rate as reference line."""
    g = df.groupby(by)[target].mean()
    if order is not None:
        g = g.reindex(order)
    ax = ax or plt.gca()
    ax.bar(g.index.astype(str), g.values * 100, color=color)
    ax.axhline(df[target].mean() * 100, color="crimson", ls="--", lw=1, label=f"moyenne globale {df[target].mean()*100:.1f} %")
    ax.set_ylabel("% de trajets en retard significatif")
    ax.set_title(title or f"Taux de retard par {by}")
    ax.tick_params(axis="x", rotation=rot)
    ax.legend()
    return g
