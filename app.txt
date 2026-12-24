"""
app.py - Streamlit app: Stem Cell Image Identification
Run with:  streamlit run app.py
"""
from io import BytesIO

import streamlit as st

import analysis as an
import figures as fg
import therapy_info as ti

st.set_page_config(page_title="Stem Cell Image Identification", page_icon="🔬", layout="wide")


# ---------------------------------------------------------------- cached helpers
@st.cache_data(show_spinner=False)
def get_demo():
    return an.make_demo_image()


@st.cache_data(show_spinner=False)
def load_uploaded(data: bytes):
    return an.load_image(BytesIO(data))


@st.cache_data(show_spinner="Analysing image...")
def run_analysis(img, mode, sigma, min_area, min_distance, thr, link_radius, n_clusters, cells_dark):
    return an.analyze(img, mode, sigma, min_area, min_distance, thr, link_radius, n_clusters, cells_dark)


# ---------------------------------------------------------------- header
st.title("🔬 Stem Cell Image Identification")
st.caption(
    "Classical image analysis (not a trained deep-learning model). It segments nuclei, measures marker "
    "fluorescence and groups cells by identity. Results are screening-level: confirm with flow cytometry, "
    "qPCR and functional assays. It cannot identify stem cell type from a plain brightfield photo."
)

# ---------------------------------------------------------------- sidebar: image
st.sidebar.header("1. Image")
source = st.sidebar.radio("Image source", ["Demo image", "Upload my image"])
truth = None
if source == "Demo image":
    img, truth = get_demo()
else:
    uploaded = st.sidebar.file_uploader("PNG, JPG or TIF", type=["png", "jpg", "jpeg", "tif", "tiff"])
    st.sidebar.caption("Fluorescence: export an RGB composite. Blue = nuclei, green = OCT4, red = SOX2.")
    if uploaded is None:
        st.info("Upload an image in the sidebar, or switch to the demo image.")
        st.stop()
    try:
        img = load_uploaded(uploaded.getvalue())
    except Exception as e:
        st.error(f"Could not read that image: {e}")
        st.stop()

# ---------------------------------------------------------------- sidebar: settings
st.sidebar.header("2. Settings")
with st.sidebar.form("settings"):
    mode = st.selectbox("Mode", ["fluorescence", "brightfield"])
    sigma = st.slider("Smoothing", 0.0, 4.0, 1.0, 0.5)
    min_area = st.slider("Min nucleus area (px)", 5, 200, 30)
    min_distance = st.slider("Min distance between nuclei", 2, 15, 5,
                             help="Lower if nuclei are merged; raise if one nucleus is split in two.")
    thr = {m: st.slider(f"{m} threshold (0 = auto)", 0.0, 1.0, 0.0, 0.05) for m in an.MARKER_CHANNELS}
    link_radius = st.slider("Colony link radius", 3, 30, 10)
    n_clusters = st.slider("Morphology clusters", 2, 6, 3)
    cells_dark = st.checkbox("Brightfield: cells darker than background", True)
    st.form_submit_button("Run analysis", type="primary")

# ---------------------------------------------------------------- run
try:
    R = run_analysis(img, mode, sigma, min_area, min_distance, thr, link_radius, n_clusters, cells_dark)
except Exception as e:
    st.error(f"Analysis failed: {e}")
    st.stop()

df = R["df"]
if df.empty:
    st.warning("No cells were detected. Try lowering 'Min nucleus area' or smoothing.")
    st.stop()

# share with the Rejection Simulator page
st.session_state["pluripotent_pct"] = float(100 * (df.identity == "Pluripotent stem cell").mean())

# ---------------------------------------------------------------- tabs
tab_res, tab_tbl, tab_final, tab_acc, tab_about = st.tabs(
    ["Results", "Cell & colony tables", "Final report", "Accuracy (demo)", "About"])

with tab_res:
    metrics = [("Cells detected", len(df)), ("Median nuclear area", f"{df.area.median():.0f} px"),
               ("Colonies (5+ cells)", len(R["colonies"]))]
    for m in R["thr"]:
        metrics.append((f"{m}+ cells", f"{100 * df[m + '+'].mean():.1f}%"))
    for col, (label, value) in zip(st.columns(len(metrics)), metrics):
        col.metric(label, value)
    st.pyplot(fg.overview_figure(R))
    st.pyplot(fg.scatter_figure(R))
    if R["thr"]:
        st.caption("Marker thresholds used: " + ",  ".join(f"{m} = {t:.2f}" for m, t in R["thr"].items()))

with tab_tbl:
    st.subheader("Identity counts")
    counts = df.identity.value_counts().rename_axis("Identity").reset_index(name="Cells")
    counts["% of cells"] = (100 * counts["Cells"] / counts["Cells"].sum()).round(1)
    st.dataframe(counts, hide_index=True)
    st.subheader("Colony summary (% composition per colony)")
    if len(R["colonies"]):
        st.dataframe(R["colonies"], hide_index=True)
    else:
        st.write("No colonies found (need 5 or more linked cells).")
    st.subheader("Per-cell table")
    st.dataframe(df)
    c1, c2 = st.columns(2)
    c1.download_button("Download cell table (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="cell_table.csv", mime="text/csv")
    c2.download_button("Download annotated image (PNG)", fg.overlay_png_bytes(R),
                       file_name="annotated_overlay.png", mime="image/png")

with tab_final:
    text, key = ti.build_final_report(R)
    st.markdown(text)
    if key:
        if st.button("Check live ClinicalTrials.gov counts"):
            try:
                t = ti.trials_snapshot(key)
                st.success(f"{t['recruiting now']} trials recruiting now, "
                           f"{t['all registered']} registered in total (registered studies, not patients treated).")
            except Exception:
                st.warning("Live trial count unavailable (needs an internet connection).")

with tab_acc:
    if truth is None:
        st.info("Ground truth exists only for the demo image. For your own images, label about 50 cells "
                "by hand and compare them with the exported cell table.")
    elif R["mode"] != "fluorescence":
        st.info("Switch the mode to 'fluorescence' to check identity accuracy on the demo image.")
    else:
        v = an.validate_against_truth(R, truth)
        st.write(f"Detected **{v['n_detected']}** cells vs **{v['n_true']}** true cells; "
                 f"**{v['n_matched']}** matched to a true cell.")
        st.metric("Identity accuracy on matched cells", f"{v['accuracy']:.1%}")
        st.write("Confusion table (rows = true identity, columns = predicted):")
        st.dataframe(v["confusion"])

with tab_about:
    st.markdown("""
**What images work?**
- **Immunofluorescence (best):** nuclei stain (DAPI/Hoechst) plus 1-2 marker channels as an RGB composite
  (blue = nuclei, green = OCT4, red = SOX2). Edit the channels in `analysis.py` if yours differ.
- **Brightfield / phase contrast:** cell counting, morphology, colonies and morphology clusters only. No identity calls.

**Tips:** use unannotated images (no scale bars or text), avoid saturated pixels, and keep the same exposure
across an experiment so thresholds are comparable.

**Limits:** identity calls are rule-based on marker intensity and shape. A trained model (e.g. Cellpose, StarDist)
and validation against your own labelled cells would be needed for anything beyond screening.
""")
