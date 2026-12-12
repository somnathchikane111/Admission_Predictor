"""Maharashtra CAP admission predictor - Streamlit UI.

Run:  streamlit run app.py
"""
import hashlib
import io
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from cutoff_ml import CutoffModel, VERDICTS, category_label, normalize, read_table

BUNDLED = Path(__file__).parent / "data" / "Prodata_filled_full_Cut_off1.xlsx"
ICON = {"Safe": "🟢 Safe", "Likely": "🟡 Likely", "Borderline": "🟠 Borderline",
        "Reach": "🔴 Reach", "Unlikely": "⚪ Unlikely"}

st.set_page_config(page_title="CAP Admission Predictor", page_icon="🎓", layout="wide")


# ----------------------------------------------------------------- data/model
@st.cache_data(show_spinner=False)
def _load(blob: bytes, name: str, year: str):
    df = read_table(io.BytesIO(blob), name)
    return normalize(df, year=year)


@st.cache_resource(show_spinner=False)
def _fit(digest: str, frames: tuple, sigma: float):
    df = pd.concat(frames, ignore_index=True)
    return CutoffModel(df, sigma=sigma)


def guess_year(name: str, i: int) -> str:
    m = re.findall(r"(20\d{2})", name)
    return m[0] if m else f"Year {i + 1}"


with st.sidebar:
    st.header("📂 Data")
    ups = st.file_uploader("Upload cut-off sheet(s) (.xlsx / .csv)", type=["xlsx", "xls", "csv"],
                           accept_multiple_files=True,
                           help="Columns: College Code, College Name, Branch Code, Branch Name, Status, "
                                "Home University, State Level (stage), Category, Merit Number, Marks "
                                "[, Seat Section] [, Year]. Upload several years to learn cut-off drift.")
    blobs = []
    if ups:
        for i, f in enumerate(ups):
            y = st.text_input(f"Year label - {f.name}", value=guess_year(f.name, i), key=f"yr{i}")
            blobs.append((f.getvalue(), f.name, y))
    elif BUNDLED.exists():
        blobs.append((BUNDLED.read_bytes(), BUNDLED.name, "2025"))
        st.caption("Using the bundled CAP Round-I 2025-26 cut-off list.")
    st.header("⚙️ Settings")
    sigma = st.slider("Cut-off uncertainty (± percentile pts)", 0.5, 8.0, 2.5, 0.5,
                      help="How much a closing cut-off may move next year. Only used when fewer than "
                           "2 years are loaded; with multi-year data it is learned automatically.")
    include_open = st.toggle("Also compete for Open (merit) seats", True,
                             help="Reserved-category candidates can also take Open seats on merit.")
    include_est = st.toggle("Include ML-estimated seats", False,
                            help="Seats whose cut-off was not published in this round are estimated by the "
                                 "gradient-boosting model. Low confidence - shown flagged.")

if not blobs:
    st.info("Upload a cut-off sheet in the sidebar to begin.")
    st.stop()

try:
    frames, reports = [], []
    for blob, name, y in blobs:
        d, rep = _load(blob, name, y)
        frames.append(d); reports.append((name, y, rep))
    digest = hashlib.md5(b"".join(b[0] for b in blobs) + str([b[2] for b in blobs]).encode()).hexdigest()
    with st.spinner("Training the cut-off model from scratch (≈10-30 s, cached afterwards)…"):
        model = _fit(digest, tuple(frames), sigma)
except Exception as e:  # noqa
    st.error(f"Could not read the data: {e}")
    st.stop()

# ------------------------------------------------------------------- inputs
st.title("🎓 CAP Admission Predictor")
st.caption("Choose your category, enter your marks (percentile) - get the colleges and branches "
           "you are likely to get.")

keys = model.category_keys
c1, c2, c3 = st.columns([2.2, 1.2, 2.2])
cat_key = c1.selectbox("Category", keys, index=0, format_func=category_label)
marks = c2.number_input("Your marks (percentile)", 0.0, 100.0, 90.0, 0.01, format="%.4f")
unis = ["Not sure / show all"] + model.universities
uni_sel = c3.selectbox("Home university (optional)", unis,
                       help="Decides whether you can use Home-University or Other-than-Home seats.")
home = None if uni_sel == unis[0] else uni_sel

best, allopt = model.recommend(cat_key, marks, home_univ=home, include_open=include_open,
                               include_estimated=include_est, sigma=None if len(model.years) > 1 else sigma)

tab1, tab2, tab3 = st.tabs(["🎯 Predictions", "📈 Model quality", "🗂 Data"])

with tab1:
    counts = best["verdict"].value_counts().reindex(VERDICTS).fillna(0).astype(int)
    m = st.columns(5)
    for col, v in zip(m, VERDICTS):
        col.metric(ICON[v], int(counts[v]))

    f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
    sel_v = f1.multiselect("Show", VERDICTS, default=["Safe", "Likely", "Borderline", "Reach"],
                           format_func=lambda v: ICON[v])
    fam = sorted(best["branch_name"].unique())
    sel_b = f2.multiselect("Branch", fam, placeholder="All branches")
    text = f3.text_input("Search college / city", placeholder="e.g. COEP, Nagpur, Pune")
    unis_f = f4.multiselect("College home university", sorted(best["home_univ"].unique()),
                            placeholder="All")

    v = best[best["verdict"].isin(sel_v)]
    if sel_b:
        v = v[v["branch_name"].isin(sel_b)]
    if unis_f:
        v = v[v["home_univ"].isin(unis_f)]
    if text:
        v = v[v["college_name"].str.contains(text, case=False, regex=False)]

    if v.empty:
        st.warning("No matches with these filters. Try lowering filters, or enable more verdicts.")
    else:
        show = pd.DataFrame({
            "Verdict": v["verdict"].map(ICON),
            "Chance %": (v["chance"] * 100).round(1),
            "College": v["college_name"], "Branch": v["branch_name"],
            "Seat category": v["category"] + v["estimated"].map({True: " (est.)", False: ""}),
            "Seat type": v["seat_type"],
            "Closing cut-off": v["cutoff"].round(4),
            "Margin": v["margin"].round(2),
            "Merit no.": v["merit"].round(0),
            "Status": v["status"], "College university": v["home_univ"],
            "Code": v["college_code"]})
        st.dataframe(show, width="stretch", hide_index=True, height=520,
                     column_config={"Chance %": st.column_config.ProgressColumn(
                         "Chance %", min_value=0, max_value=100, format="%.0f%%")})
        d1, d2 = st.columns([1, 5])
        d1.download_button("⬇ CSV", show.to_csv(index=False).encode(), "my_predictions.csv", "text/csv")
        buf = io.BytesIO()
        show.to_excel(buf, index=False)
        d2.download_button("⬇ Excel", buf.getvalue(), "my_predictions.xlsx")

        with st.expander("See every seat category you qualify for in one college"):
            pick = st.selectbox("College - branch", v["college_name"] + "  |  " + v["branch_name"] +
                                "  |  " + v["bid"], key="pick")
            bid = pick.split("  |  ")[-1]
            det = allopt[allopt["bid"] == bid][["category", "seat_type", "cutoff", "margin", "chance",
                                                "verdict", "estimated"]].copy()
            det["chance"] = (det["chance"] * 100).round(1)
            st.dataframe(det.round(3), hide_index=True, width="stretch")

        top = v.head(15).assign(label=lambda x: x["college_name"].str[:38] + " - " + x["branch_name"].str[:22])
        ch = alt.Chart(top).mark_bar().encode(
            x=alt.X("chance:Q", title="Chance", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("label:N", sort="-x", title=None),
            color=alt.Color("verdict:N", scale=alt.Scale(domain=VERDICTS,
                            range=["#2e7d32", "#9e9d24", "#ef6c00", "#c62828", "#9e9e9e"]), legend=None),
            tooltip=["college_name", "branch_name", "category", alt.Tooltip("cutoff:Q", format=".3f"),
                     alt.Tooltip("chance:Q", format=".0%")])
        st.subheader("Top matches")
        st.altair_chart(ch, width="stretch")

    st.caption(f"ℹ️ Chance = probability that your marks ≥ the seat's closing cut-off, using a logistic "
               f"curve with uncertainty ±{model.sigma:.1f} pts ({model.sigma_source}). Verdict bands: "
               f"Safe ≥85%, Likely ≥60%, Borderline ≥35%, Reach ≥10%. This is guidance based on past "
               f"cut-offs, not a guarantee - always check the official CAP rounds.")

with tab2:
    st.subheader("From-scratch gradient-boosting cut-off estimator")
    mt = model.metrics
    if mt:
        a, b, c, d = st.columns(4)
        a.metric("Hold-out MAE", f"{mt['mae']:.2f} pts", f"{mt['baseline_mae'] - mt['mae']:.2f} better than baseline",
                 help="Mean absolute error on 20% unseen seats")
        b.metric("Baseline MAE", f"{mt['baseline_mae']:.2f} pts", help="Predict the branch's average cut-off")
        c.metric("RMSE", f"{mt['rmse']:.2f}")
        d.metric("R²", f"{mt['r2']:.2f}")
        st.caption(f"Trained on {mt['n_train']:,} seats, validated on {mt['n_val']:,} unseen seats. "
                   "Estimated-seat chances automatically add this error to their uncertainty. "
                   "Low-demand seats are noisy, so treat estimated seats as rough hints.")
        l, r = st.columns(2)
        sc = model.val_df.sample(min(3000, len(model.val_df)), random_state=0)
        l.altair_chart(alt.Chart(sc).mark_circle(opacity=0.35, size=18).encode(
            x=alt.X("actual:Q", title="Actual cut-off"), y=alt.Y("predicted:Q", title="Predicted"),
            tooltip=["category", "branch"]).properties(title="Predicted vs actual (hold-out)", height=320)
            + alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(color="red").encode(x="x", y="y"),
            width="stretch")
        imp = model.importance.reset_index(); imp.columns = ["feature", "importance"]
        r.altair_chart(alt.Chart(imp).mark_bar().encode(x="importance:Q", y=alt.Y("feature:N", sort="-x"))
                       .properties(title="Feature importance", height=320), width="stretch")
        st.line_chart(pd.Series(mt["history"], name="Hold-out MAE per boosting round"))
    else:
        st.info("Not enough rows to hold out a validation set.")
    st.markdown(f"**Years loaded:** {', '.join(model.years)}  \n**Uncertainty:** ±{model.sigma:.2f} pts "
                f"({model.sigma_source})")

with tab3:
    for name, y, rep in reports:
        st.write(f"**{name}** (year {y}) - {rep['rows_kept']:,} rows kept of {rep['rows_in']:,}; "
                 f"{rep['colleges']} colleges, {rep['branches']} branches, {rep['categories']} categories"
                 + (f"; ⚠ {rep['rows_dropped']} rows dropped (missing category / marks)" if rep["rows_dropped"] else ""))
    st.dataframe(model.table[["college_name", "branch_name", "category", "section", "latest_cutoff",
                              "expected_cutoff", "n_years", "merit", "home_univ", "status"]].head(2000),
                 width="stretch", hide_index=True)
