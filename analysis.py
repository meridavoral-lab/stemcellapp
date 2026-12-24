"""
analysis.py - the analysis engine for the Stem Cell Image Identification app.
Taken from the notebook, with the Colab / ipywidgets parts removed.
"""
import warnings
warnings.filterwarnings("ignore")

from io import BytesIO

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import io, filters, measure, morphology, segmentation, feature, color
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---- EDIT to match your staining ----
NUC_CH = 2                                   # 0=red, 1=green, 2=blue
MARKER_CHANNELS = {"OCT4": 1, "SOX2": 0}     # marker name -> colour channel

# ---- EDIT to define identities. First matching row wins. ----
# (label, markers that must be POSITIVE, markers that must be NEGATIVE)
IDENTITY_TABLE = [
    ("Pluripotent stem cell",              {"OCT4", "SOX2"}, set()),
    ("Neural progenitor-like",             {"SOX2"},         {"OCT4"}),
    ("OCT4-only (transitional/ambiguous)", {"OCT4"},         {"SOX2"}),
    ("Differentiated / marker-negative",   set(),            {"OCT4", "SOX2"}),
]
ID_COLORS = {
    "Pluripotent stem cell": (0.1, 1.0, 0.3),
    "Neural progenitor-like": (1.0, 0.85, 0.1),
    "OCT4-only (transitional/ambiguous)": (1.0, 0.45, 0.1),
    "Differentiated / marker-negative": (0.6, 0.6, 0.6),
    "Other": (1.0, 0.2, 0.8),
}


# ----------------------------------------------------------------------
# Demo image
# ----------------------------------------------------------------------
def make_demo_image(size=512, seed=0):
    rng = np.random.default_rng(seed); H = W = size
    dapi, oct4, sox2 = (np.zeros((H, W)) for _ in range(3))
    placed, truth = [], []

    def place(cx, cy, a, b, theta, label, o_pos, s_pos):
        if any((px - cx)**2 + (py - cy)**2 < 13**2 for px, py in placed): return False
        r = int(max(a, b)) + 5
        y0, y1, x0, x1 = max(0, int(cy)-r), min(H, int(cy)+r+1), max(0, int(cx)-r), min(W, int(cx)+r+1)
        yy, xx = np.mgrid[y0:y1, x0:x1]; dx, dy = xx - cx, yy - cy
        u = dx*np.cos(theta) + dy*np.sin(theta); v = -dx*np.sin(theta) + dy*np.cos(theta)
        d = np.sqrt((u/a)**2 + (v/b)**2); blob = 1 / (1 + np.exp((d - 1) * 7))
        dapi[y0:y1, x0:x1] = np.maximum(dapi[y0:y1, x0:x1], blob * rng.uniform(0.6, 1.0))
        lo = lambda: max(0, rng.normal(0.06, 0.03)); hi = lambda: np.clip(rng.normal(0.8, 0.1), 0.4, 1)
        oct4[y0:y1, x0:x1] = np.maximum(oct4[y0:y1, x0:x1], blob * (hi() if o_pos else lo()))
        sox2[y0:y1, x0:x1] = np.maximum(sox2[y0:y1, x0:x1], blob * (hi() if s_pos else lo()))
        placed.append((cx, cy)); truth.append(dict(x=cx, y=cy, label=label)); return True

    def in_disk(cx, cy, R):
        rr, th = R * np.sqrt(rng.random()), rng.uniform(0, 2*np.pi)
        return cx + rr*np.cos(th), cy + rr*np.sin(th), rr / R

    for cx, cy in [(110, 110), (400, 120), (120, 400)]:  # pluripotent colonies
        cx, cy = cx + rng.uniform(-15, 15), cy + rng.uniform(-15, 15)
        for _ in range(220):
            x, y, f = in_disk(cx, cy, 60)
            pos = not (f > 0.8 and rng.random() < 0.35)  # edge cells sometimes differentiate
            place(x, y, 6, 5.2, rng.uniform(0, np.pi),
                  "Pluripotent stem cell" if pos else "Differentiated / marker-negative", pos, pos)
    for cx, cy in [(390, 390), (260, 250)]:              # neural-like colonies
        cx, cy = cx + rng.uniform(-15, 15), cy + rng.uniform(-15, 15)
        for _ in range(150):
            x, y, f = in_disk(cx, cy, 45)
            place(x, y, 9, 4.5, np.arctan2(y-cy, x-cx) + np.pi/2, "Neural progenitor-like", False, True)
    for _ in range(40):                                  # scattered differentiated cells
        place(*rng.uniform(15, size-15, 2), 10, 8, rng.uniform(0, np.pi),
              "Differentiated / marker-negative", False, False)

    img = np.stack([sox2, oct4, dapi], -1)               # R=SOX2, G=OCT4, B=DAPI
    img = filters.gaussian(img, sigma=1, channel_axis=-1) + 0.03 + rng.normal(0, 0.02, img.shape)
    return np.clip(img, 0, 1), pd.DataFrame(truth)


# ----------------------------------------------------------------------
# Loading your own image (file path OR an uploaded file object)
# ----------------------------------------------------------------------
def load_image(source):
    if hasattr(source, "read"):                          # Streamlit upload / file object
        im = io.imread(BytesIO(source.read()))
    else:                                                # path on disk
        im = io.imread(source)
    if im.ndim == 2: im = np.stack([im] * 3, -1)
    im = im[..., :3].astype(float)
    for c in range(3):                                   # stretch each channel to 0-1
        lo, hi = np.percentile(im[..., c], (0.5, 99.8))
        im[..., c] = np.clip((im[..., c] - lo) / (hi - lo + 1e-9), 0, 1)
    return im


# ----------------------------------------------------------------------
# Analysis engine
# ----------------------------------------------------------------------
def segment(mask, min_area=30, min_distance=5):
    mask = morphology.remove_small_objects(mask, min_area)
    mask = ndi.binary_fill_holes(mask)
    dist = filters.gaussian(ndi.distance_transform_edt(mask), 1)
    pk = feature.peak_local_max(dist, min_distance=min_distance, labels=measure.label(mask), exclude_border=False)
    mk = np.zeros(mask.shape, int); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    return segmentation.watershed(-dist, mk, mask=mask)


def extract_features(labels, img, markers, min_area):
    bgmask = ~ndi.binary_dilation(labels > 0, structure=morphology.disk(6))
    bg = {m: np.median(img[..., c][bgmask]) if bgmask.any() else 0 for m, c in markers.items()}
    rows = []
    for p in measure.regionprops(labels):
        if p.area < min_area: continue
        r = dict(cell_id=p.label, y=p.centroid[0], x=p.centroid[1], area=p.area, eccentricity=p.eccentricity,
                 solidity=p.solidity, circularity=min(1.0, 4 * np.pi * p.area / (p.perimeter**2 + 1e-9)))
        for m, c in markers.items():
            r[m] = max(0.0, img[p.coords[:, 0], p.coords[:, 1], c].mean() - bg[m])
        rows.append(r)
    return pd.DataFrame(rows)


def call_positive(df, markers, overrides):
    thr = {}
    for m in markers:
        v = df[m].values
        if overrides.get(m): t = overrides[m]
        elif v.max() - v.min() < 0.15: t = 0.3            # nearly uniform: use an absolute cut-off
        else: t = filters.threshold_otsu(v)
        df[m + "+"] = v > t; thr[m] = float(t)
    return thr


def assign_identity(row, markers):
    pos = {m for m in markers if row[m + "+"]}
    for label, need_pos, need_neg in IDENTITY_TABLE:
        if need_pos <= pos and not (need_neg & pos): return label
    return "Other"


def find_colonies(labels, df, link_radius=10, min_cells=5):
    linked = ndi.binary_dilation(labels > 0, structure=morphology.disk(link_radius))
    col = measure.label(linked)
    df["colony"] = col[df.y.astype(int).clip(0, col.shape[0]-1), df.x.astype(int).clip(0, col.shape[1]-1)]
    counts = df.colony.value_counts()
    df.loc[df.colony.isin(counts[counts < min_cells].index), "colony"] = 0
    rows = []
    for cid in sorted(c for c in df.colony.unique() if c > 0):
        sub = df[df.colony == cid]; reg = measure.regionprops((col == cid).astype(int))[0]
        r = dict(colony=cid, n_cells=len(sub), area_px=int(reg.area), compactness=round(reg.solidity, 2))
        for ident, frac in sub.identity.value_counts(normalize=True).items(): r[ident] = round(100 * frac, 1)
        rows.append(r)
    return pd.DataFrame(rows).fillna(0)


def make_overlay(img, labels, df):
    out = np.clip(img * 1.4, 0, 1).copy(); edge = segmentation.find_boundaries(labels, mode="inner")
    for ident in df.identity.unique():
        ids = df.loc[df.identity == ident, "cell_id"].values
        out[np.isin(labels, ids) & edge] = ID_COLORS.get(ident, (1, 1, 1))
    return out


def analyze(img, mode="fluorescence", sigma=1.0, min_area=30, min_distance=5, thr_overrides=None,
            link_radius=10, n_clusters=3, cells_dark=True):
    thr_overrides = thr_overrides or {}
    if mode == "fluorescence":
        sm = filters.gaussian(img[..., NUC_CH], sigma); markers = MARKER_CHANNELS
        labels = segment(sm > filters.threshold_otsu(sm), min_area, min_distance)
    else:
        g = color.rgb2gray(img); g = 1 - g if cells_dark else g
        sm = filters.gaussian(g, max(sigma, 1.5)); markers = {}
        sm = sm - filters.gaussian(sm, 30)
        labels = segment(sm > filters.threshold_otsu(sm), min_area, min_distance)
    df = extract_features(labels, img, markers, min_area)
    thr = call_positive(df, markers, thr_overrides) if markers else {}
    if markers: df["identity"] = df.apply(lambda r: assign_identity(r, markers), axis=1)
    feats = ["area", "eccentricity", "solidity", "circularity"] + list(markers)
    k = min(n_clusters, len(df))
    Z = StandardScaler().fit_transform(df[feats]); df["cluster"] = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    if not markers: df["identity"] = "Morphotype " + (df.cluster + 1).astype(str)
    pca = PCA(2).fit_transform(Z) if len(df) > 2 else np.zeros((len(df), 2))
    colonies = find_colonies(labels, df, link_radius)
    return dict(img=img, labels=labels, df=df, thr=thr, colonies=colonies, pca=pca, markers=markers,
                overlay=make_overlay(img, labels, df), mode=mode)


# ----------------------------------------------------------------------
# Accuracy check against the demo image's known cells (notebook Step 7)
# ----------------------------------------------------------------------
def validate_against_truth(R, truth):
    df = R["df"]
    d, j = cKDTree(truth[["x", "y"]].values).query(df[["x", "y"]].values)
    ok = d < 9
    cmp = pd.DataFrame(dict(true=truth.label.values[j][ok], predicted=df.identity.values[ok]))
    accuracy = (cmp.true == cmp.predicted).mean()
    return dict(n_detected=len(df), n_true=len(truth), n_matched=int(ok.sum()),
                accuracy=accuracy, confusion=pd.crosstab(cmp.true, cmp.predicted))


if __name__ == "__main__":
    # Quick self-test: run `python analysis.py`
    IMG, TRUTH = make_demo_image()
    R = analyze(IMG)
    v = validate_against_truth(R, TRUTH)
    print(f"Cells detected: {len(R['df'])}   Colonies: {len(R['colonies'])}")
    print(f"Identity accuracy on demo image: {v['accuracy']:.1%}")
    print(R["df"].identity.value_counts().to_string())
