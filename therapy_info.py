"""
therapy_info.py - the notebook's Step 8 (final report), rewritten to RETURN text
instead of printing it. The reference table below is copied from the notebook
(researched Oct 2026). Check primary sources before relying on it.
"""
import pandas as pd

from analysis import IDENTITY_TABLE

THERAPY_INFO = {
    "hematopoietic": dict(
        name="Hematopoietic stem cells (HSC)",
        uses=["Leukemias, lymphomas and multiple myeloma (most common)",
              "Sickle cell disease and thalassemia",
              "Severe immune deficiencies and bone marrow failure",
              "Over 70 diseases in total; also the platform for gene-modified HSC therapies"],
        status="Established standard of care (bone marrow, peripheral blood and cord blood transplantation).",
        patients="About 90,000 first transplants per year worldwide (WBMT; roughly 53% autologous, 47% allogeneic); more than 1.5 million cumulative by 2019. Donor registries hold over 44 million potential donors (WMDA, Jan 2026)."),
    "mesenchymal": dict(
        name="Mesenchymal stromal/stem cells (MSC)",
        uses=["FDA-approved: Ryoncil (remestemcel-L), approved Dec 2024 for steroid-refractory acute graft-versus-host disease in children aged 2 months and older (first FDA-approved MSC therapy)",
              "Investigational: osteoarthritis, Crohn's fistula, heart failure, ARDS, and other inflammatory conditions"],
        status="One FDA-approved product (paediatric SR-aGVHD); most other uses are still in clinical trials. Unapproved MSC clinics are a known regulatory concern.",
        patients="No global count. The approval rested on a 54-child trial; Mesoblast reported Ryoncil net revenue of US$115 million for the year ended 30 June 2026."),
    "pluripotent": dict(
        name="Pluripotent stem cells (iPSC / ESC) - used as DERIVED cells, never as undifferentiated cells",
        uses=["Japan (March 2026, conditional and time-limited approval): AMCHEPRY, iPSC-derived dopaminergic neural progenitors for Parkinson's disease",
              "Japan (March 2026, conditional approval): ReHeart, iPSC-derived cardiomyocyte sheets for severe ischemic cardiomyopathy",
              "Clinical trials: retinal pigment epithelium (macular degeneration), diabetes (islet cells), spinal cord injury, corneal disease and others"],
        status="First iPSC-derived products approved (Japan only, conditional). Undifferentiated pluripotent cells are not transplanted because they can form teratomas.",
        patients="No reliable global count; the products are newly approved and the Parkinson's approval followed a small Kyoto University trial. Authorities require multi-year follow-up of every treated patient."),
    "neural": dict(
        name="Neural stem / progenitor cells (NSC)",
        uses=["Investigational: ALS, spinal cord injury, stroke, Parkinson's disease, and some inherited myelin disorders",
              "Related approved product: AMCHEPRY (Japan, 2026) uses iPSC-derived neural progenitors for Parkinson's"],
        status="No NSC product is routinely approved in the major markets that I could confirm; treatment is limited to clinical trials.",
        patients="Trial participants only (typically tens per study)."),
}

STEM_LABELS = [l for l, _, _ in IDENTITY_TABLE if "Differentiated" not in l and "ambiguous" not in l]

TRIAL_TERMS = {"hematopoietic": "hematopoietic stem cell transplantation",
               "mesenchymal": "mesenchymal stem cell OR mesenchymal stromal cell",
               "pluripotent": "induced pluripotent stem cell OR embryonic stem cell",
               "neural": "neural stem cell OR neural progenitor"}


def match_key(label):
    for key in THERAPY_INFO:
        if key in label.lower():
            return key
    return None


def trials_snapshot(key):
    """Live registered-trial counts from ClinicalTrials.gov (needs internet)."""
    import requests
    url = "https://clinicaltrials.gov/api/v2/studies"
    out = {}
    for name, status in [("recruiting now", "RECRUITING"), ("all registered", None)]:
        params = {"query.intr": TRIAL_TERMS[key], "countTotal": "true", "pageSize": 1}
        if status:
            params["filter.overallStatus"] = status
        out[name] = requests.get(url, params=params, timeout=20).json().get("totalCount")
    return out


def build_final_report(R):
    """Returns (markdown_text, therapy_key_or_None)."""
    df, colonies = R["df"], R["colonies"]
    if R["mode"] != "fluorescence":
        return (f"Brightfield mode has no marker data, so the stem cell **type** cannot be assigned.\n\n"
                f"Cells detected: **{len(df)}**   |   Colonies: **{len(colonies)}**"), None

    stem = df[df.identity.isin(STEM_LABELS)]
    if stem.empty:
        return (f"Cells detected: **{len(df)}**   |   Colonies: **{len(colonies)}**\n\n"
                "No stem-like cells found with the current marker calls. "
                "Check the thresholds and the identity table."), None

    counts = stem.identity.value_counts()
    dom = counts.index[0]
    md = [f"### 1) Stem cell type: {dom}",
          f"{counts.iloc[0]} of {len(df)} cells ({100 * counts.iloc[0] / len(df):.0f}% of all cells); "
          f"{100 * len(stem) / len(df):.0f}% of cells are stem-like overall."]
    for lab, n in counts.iloc[1:].items():
        md.append(f"- also present: {lab} ({n} cells, {100 * n / len(df):.0f}%)")

    col_type = {}
    for cid, sub in df[df.colony > 0].groupby("colony"):
        s = sub[sub.identity.isin(STEM_LABELS)]
        col_type[cid] = s.identity.value_counts().idxmax() if len(s) else "No stem-cell identity"
    md.append(f"\n### 2) Colonies present: {len(colonies)}  (clusters of 5 or more cells)")
    for lab, n in pd.Series(col_type, dtype=object).value_counts().items():
        md.append(f"- {n} x {lab}")
    md.append(f"- {int((df.colony == 0).sum())} cells are isolated (not in a colony)")

    key = match_key(dom)
    if key:
        info = THERAPY_INFO[key]
        md.append(f"\n### 3) Where it is used in therapy: {info['name']}")
        md += [f"- {u}" for u in info["uses"]]
        md.append(f"\n**Status:** {info['status']}")
        md.append(f"\n### 4) Patients currently using it\n{info['patients']}")
    else:
        md.append("\nNo therapy reference entry for this label. Add one to THERAPY_INFO in therapy_info.py.")

    md.append("\n*Identity calls are screening-level, from marker intensity and shape. Confirm with flow "
              "cytometry, qPCR and functional assays. Therapy information was researched in October 2026; "
              "check the primary sources for updates.*")
    return "\n".join(md), key
