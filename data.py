"""Loading, cleaning and understanding CAP cut-off sheets (.xlsx / .csv)."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

ALIASES = {
    "college_code": ["college code", "collegecode", "inst code", "institute code"],
    "college_name": ["college name", "collegename", "institute", "institute name"],
    "branch_code": ["branch code", "branchcode", "course code"],
    "branch_name": ["branch name", "branchname", "branch", "course name", "course"],
    "status": ["status", "college status"],
    "home_univ": ["home university", "homeuniversity", "university"],
    "stage": ["state level", "stage", "round stage", "cap stage"],
    "category": ["category", "seat type", "seat code", "cat"],
    "merit": ["merit number", "merit no", "merit", "rank", "cutoff rank", "closing rank"],
    "marks": ["marks", "percentile", "merit percentile", "cutoff", "closing percentile", "score"],
    "section": ["seat section", "section", "seat group"],
    "year": ["year", "academic year", "cap year"],
}
REQUIRED = ["college_code", "college_name", "branch_name", "category", "marks"]

_RX = re.compile(r"^(PWDR|PWD|DEFR|DEF|G|L)(OPEN|SEBC|OBC|SC|ST|VJ|NT1|NT2|NT3)([SHO])$")
QUOTA_NAME = {"G": "General", "L": "Ladies", "PWD": "PWD", "PWDR": "PWD (Reserved)",
              "DEF": "Defence", "DEFR": "Defence (Reserved)"}
RES_NAME = {"OPEN": "Open", "OBC": "OBC", "SEBC": "SEBC", "SC": "SC", "ST": "ST", "VJ": "VJ/DT",
            "NT1": "NT-1", "NT2": "NT-2", "NT3": "NT-3"}
SPECIAL_NAME = {"TFWS": "TFWS (Tuition Fee Waiver)", "EWS": "EWS", "ORPHAN": "Orphan",
                "MI": "Minority (MI)"}


def parse_category(code: str):
    """'GOBCS' -> ('G','OBC','S','GOBC').  Specials like TFWS -> ('SP','TFWS','','TFWS')."""
    code = str(code).strip().upper()
    m = _RX.match(code)
    if m:
        q, r, s = m.groups()
        return q, r, s, q + r
    return "SP", code, "", code


def category_label(key: str) -> str:
    """Human label for a suffix-less category key such as 'LOBC'."""
    if key in SPECIAL_NAME:
        return SPECIAL_NAME[key]
    m = re.match(r"^(PWDR|PWD|DEFR|DEF|G|L)(OPEN|SEBC|OBC|SC|ST|VJ|NT1|NT2|NT3)$", key)
    if m:
        return f"{QUOTA_NAME[m.group(1)]} - {RES_NAME[m.group(2)]}  ({key})"
    return key


def read_table(file, name: str | None = None) -> pd.DataFrame:
    """Read an uploaded/streamed/pathlike .xlsx/.xls/.csv into a DataFrame."""
    name = (name or getattr(file, "name", str(file))).lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            if hasattr(file, "seek"):
                file.seek(0)
            return pd.read_csv(file, encoding="latin-1")
    return pd.read_excel(file)


def _rename(df: pd.DataFrame) -> pd.DataFrame:
    low = {re.sub(r"\s+", " ", str(c)).strip().lower(): c for c in df.columns}
    ren = {}
    for std, al in ALIASES.items():
        for a in al:
            if a in low and low[a] not in ren:
                ren[low[a]] = std
                break
    return df.rename(columns=ren)


def normalize(df: pd.DataFrame, year=None):
    """Return (clean_df, report). Raises ValueError if required columns are absent."""
    raw_rows = len(df)
    d = _rename(df.copy())
    missing = [c for c in REQUIRED if c not in d.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing) +
                         ". Expected columns like: College Code, College Name, Branch Code, "
                         "Branch Name, Status, Home University, State Level, Category, "
                         "Merit Number, Marks.")
    for c, default in [("branch_code", None), ("status", ""), ("home_univ", ""), ("stage", 1),
                       ("merit", np.nan), ("section", None), ("year", year)]:
        if c not in d.columns:
            d[c] = default
    if d["branch_code"].isna().all():
        d["branch_code"] = d["branch_name"]
    d["marks"] = pd.to_numeric(d["marks"], errors="coerce")
    d["merit"] = pd.to_numeric(d["merit"], errors="coerce")
    d["stage"] = pd.to_numeric(d["stage"], errors="coerce").fillna(1).astype(int)
    d["category"] = d["category"].astype("string").str.strip().str.upper()
    bad = d["category"].isna() | d["marks"].isna() | d["college_code"].isna() | d["branch_name"].isna()
    dropped = int(bad.sum())
    d = d[~bad].copy()
    for c in ["college_code", "branch_code"]:
        d[c] = d[c].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    for c in ["college_name", "branch_name", "status", "home_univ"]:
        d[c] = d[c].fillna("").astype(str).str.strip()
    d["category"] = d["category"].astype(str)
    if d["section"].notna().any():
        d["section"] = d["section"].fillna("").astype(str).str.strip()
    else:
        d["section"] = ""
    d["year"] = d["year"].fillna("0").astype(str)
    parsed = d["category"].map(parse_category)
    d["quota"] = parsed.map(lambda t: t[0]); d["res"] = parsed.map(lambda t: t[1])
    d["suffix"] = parsed.map(lambda t: t[2]); d["key"] = parsed.map(lambda t: t[3])
    d["rel"] = [_relation(s, suf) for s, suf in zip(d["section"], d["suffix"])]
    d["bid"] = d["college_code"] + "-" + d["branch_code"]
    cols = ["bid", "college_code", "college_name", "branch_code", "branch_name", "status",
            "home_univ", "stage", "category", "merit", "marks", "section", "year",
            "quota", "res", "suffix", "key", "rel"]
    report = {"rows_in": raw_rows, "rows_kept": len(d), "rows_dropped": dropped,
              "colleges": d["college_code"].nunique(), "branches": d["bid"].nunique(),
              "categories": d["category"].nunique()}
    return d[cols].reset_index(drop=True), report


def _relation(section: str, suffix: str) -> str:
    """Which candidates may use this seat: 'all', 'home' (candidate's university == college's
    home university) or 'other' (candidate from another university)."""
    s = (section or "").lower()
    if s:
        if "state level" in s or "all india" in s:
            return "all"
        if s.endswith("to other than home university candidates"):
            return "other"
        if s.endswith("to home university candidates"):
            return "home"
    return {"H": "home", "O": "other"}.get(suffix, "all")
