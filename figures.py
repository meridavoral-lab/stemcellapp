"""
figures.py - turns analysis results into matplotlib figures (no plt.show / print).
These replace the plotting parts of the notebook's report() function.
"""
from io import BytesIO

from matplotlib.figure import Figure
from matplotlib import image as mpimg

from analysis import ID_COLORS


def overview_figure(R):
    """Input image | segmented + identified overlay | composition bar chart."""
    df = R["df"]
    ids = df.identity.value_counts()
    fig = Figure(figsize=(16, 5))
    ax = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 0.9]})
    ax[0].imshow(R["img"]); ax[0].set_title("Input image")
    ax[1].imshow(R["overlay"]); ax[1].set_title(f"Segmented + identified  ({len(df)} cells)")
    cols = [ID_COLORS.get(i, (0.4, 0.6, 0.9)) for i in ids.index]
    ax[2].barh(list(ids.index[::-1]), list((100 * ids / ids.sum()).values[::-1]), color=cols[::-1])
    ax[2].set_xlabel("% of cells"); ax[2].set_title("Composition")
    for a in ax[:2]:
        a.axis("off")
    fig.tight_layout()
    return fig


def scatter_figure(R):
    """Morphology scatter (area vs circularity) and PCA plot, coloured by identity."""
    df = R["df"]
    fig = Figure(figsize=(11, 4))
    ax = fig.subplots(1, 2)
    for ident, sub in df.groupby("identity"):
        c = ID_COLORS.get(ident)
        ax[0].scatter(sub.area, sub.circularity, s=14, label=ident, color=c)
        ax[1].scatter(R["pca"][sub.index, 0], R["pca"][sub.index, 1], s=14, color=c)
    ax[0].set_xlabel("Nuclear area (px)"); ax[0].set_ylabel("Circularity")
    ax[0].set_title("Morphology"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
    ax[1].set_title("PCA of all features (coloured by identity)")
    fig.tight_layout()
    return fig


def overlay_png_bytes(R):
    """The annotated overlay as PNG bytes, for a download button."""
    buf = BytesIO()
    mpimg.imsave(buf, R["overlay"], format="png")
    return buf.getvalue()
