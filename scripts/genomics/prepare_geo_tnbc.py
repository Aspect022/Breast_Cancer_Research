"""Build the model-ready GEO TNBC pCR/RD tables from public GEO series matrices.

This is the step that turns raw GEO downloads into the files run_genomic.py
expects:

    data/geo_tnbc/processed/combined_325_genes_100.csv
    data/geo_tnbc/processed/combined_325_genes_500.csv
    data/geo_tnbc/processed/combined_325_genes_1000.csv
    data/geo_tnbc/processed/labels_pcr_rd.csv
    data/geo_tnbc/processed/batches.csv
    data/geo_tnbc/processed/prep_report.json

(The "325" in the filenames is kept for config compatibility; the real
sample count after filtering is written to prep_report.json.)

Steps:
    1. Download <GSE>_series_matrix.txt.gz for each cohort (NCBI GEO FTP).
    2. Parse per-sample clinical characteristics (keys differ per cohort and
       the characteristic rows are NOT aligned across samples, so every sample
       is parsed as its own key:value dictionary).
    3. Keep triple-negative samples (ER-, PR-, HER2-) with a pCR/RD label.
    4. log2-transform cohorts delivered on a linear scale (e.g. GSE20271 MAS5).
    5. Keep probes shared by all platforms (GPL96 subset of GPL570), optionally
       map to gene symbols (max-variance probe per gene).
    6. Per-cohort gene-wise standardisation (location/scale batch correction).
    7. Remove cross-cohort duplicate patients (GSE25066 is a SuperSeries that
       re-uses MDACC patients; duplicates are found by profile correlation).
    8. Select the top-N most variable genes. Selection is UNSUPERVISED (labels
       are never used), so it does not leak label information into CV folds.

Usage:
    python scripts/genomics/prepare_geo_tnbc.py --root data/geo_tnbc
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_COHORTS = ["GSE25066", "GSE20271", "GSE20194", "GSE32646"]
TOP_N = [100, 500, 1000]

# Characteristic keys (lower-cased) for each clinical field, in priority order.
ER_KEYS = ["er_status_ihc", "er status ihc", "er_status", "er status"]
PR_KEYS = ["pr_status_ihc", "pr status ihc", "pr_status", "pr status"]
HER2_KEYS = ["her2_status", "her2 status fish", "her2 status", "her 2 status"]
RESPONSE_KEYS = [
    "pathologic_response_pcr_rd",
    "pathologic response pcr ncr",
    "pcr_vs_rd",
    "pcr or rd",
]

NEGATIVE = {"n", "neg", "negative", "0", "-"}
POSITIVE = {"p", "pos", "positive", "1", "+"}


def geo_prefix(gse: str) -> str:
    return re.sub(r"\d{1,3}$", "nnn", gse) if len(gse) > 6 else "GSEnnn"


def download(url: str, out_path: str, retries: int = 5) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".part"
    for attempt in range(1, retries + 1):
        try:
            print(f"  downloading {url} (attempt {attempt})")
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            os.replace(tmp, out_path)
            return
        except Exception as exc:  # network hiccups on clusters are common
            print(f"  download failed: {exc}")
            time.sleep(10 * attempt)
    raise RuntimeError(f"Could not download {url}")


def ensure_series_matrix(gse: str, raw_dir: str) -> str:
    path = os.path.join(raw_dir, f"{gse}_series_matrix.txt.gz")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{geo_prefix(gse)}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    download(url, path)
    return path


def parse_series_matrix(path: str) -> Tuple[List[str], List[Dict[str, str]], str, pd.DataFrame]:
    """Return (sample_ids, per-sample characteristics, platform, probe x sample matrix)."""
    sample_ids: List[str] = []
    chars: List[Dict[str, str]] = []
    platform = ""
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]]
                chars = [dict() for _ in sample_ids]
            elif line.startswith("!Sample_platform_id"):
                platform = line.rstrip("\n").split("\t")[1].strip('"')
            elif line.startswith("!Sample_characteristics_ch1"):
                values = [v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]]
                for i, value in enumerate(values):
                    if ":" in value:
                        key, val = value.split(":", 1)
                        chars[i][key.strip().lower()] = val.strip()
            elif line.startswith("!series_matrix_table_begin"):
                break
        table = pd.read_csv(fh, sep="\t", index_col=0, comment="!", low_memory=False)
    table.index = table.index.astype(str).str.strip('"')
    table.columns = [c.strip('"') for c in table.columns]
    table = table.apply(pd.to_numeric, errors="coerce")
    return sample_ids, chars, platform, table


def first_value(sample_chars: Dict[str, str], keys: List[str]) -> Optional[str]:
    for key in keys:
        if key in sample_chars:
            return sample_chars[key].strip().lower()
    return None


def receptor_status(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    if value in NEGATIVE:
        return 0
    if value in POSITIVE:
        return 1
    return None  # indeterminate / NA


def response_label(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    if value == "pcr":
        return 1
    if value in {"rd", "ncr", "residual disease"}:
        return 0
    return None


def load_cohort(gse: str, raw_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    path = ensure_series_matrix(gse, raw_dir)
    sample_ids, chars, platform, table = parse_series_matrix(path)

    rows = []
    for gsm, sc in zip(sample_ids, chars):
        er = receptor_status(first_value(sc, ER_KEYS))
        pr = receptor_status(first_value(sc, PR_KEYS))
        her2 = receptor_status(first_value(sc, HER2_KEYS))
        resp = response_label(first_value(sc, RESPONSE_KEYS))
        rows.append({"sample_id": gsm, "er": er, "pr": pr, "her2": her2, "label": resp})
    clin = pd.DataFrame(rows).set_index("sample_id")

    tnbc = clin[(clin["er"] == 0) & (clin["pr"] == 0) & (clin["her2"] == 0) & clin["label"].notna()]
    expr = table[[c for c in tnbc.index if c in table.columns]].astype("float64")

    # log2 when the cohort is delivered on a linear scale (MAS5 signal ~ 10..20000).
    finite = expr.to_numpy()[np.isfinite(expr.to_numpy())]
    logged = False
    if finite.size and np.nanpercentile(finite, 99) > 100:
        expr = np.log2(expr.clip(lower=1.0))
        logged = True

    info = {
        "platform": platform,
        "n_samples_total": len(sample_ids),
        "n_with_label": int(clin["label"].notna().sum()),
        "n_tnbc_labeled": int(len(tnbc)),
        "n_tnbc_pcr": int((tnbc["label"] == 1).sum()),
        "log2_applied": logged,
    }
    print(f"  {gse} [{platform}] total={info['n_samples_total']} labeled={info['n_with_label']} "
          f"TNBC+label={info['n_tnbc_labeled']} (pCR={info['n_tnbc_pcr']}) log2={logged}")
    labels = tnbc[["label"]].astype(int).assign(cohort=gse)
    return expr.T, labels, info  # samples x probes


def load_gpl96_symbols(raw_dir: str) -> Optional[pd.Series]:
    """Probe -> gene symbol from the GEO GPL96 annotation (optional)."""
    path = os.path.join(raw_dir, "GPL96.annot.gz")
    try:
        if not os.path.exists(path):
            download("https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz", path)
        with gzip.open(path, "rt", errors="replace") as fh:
            for line in fh:
                if line.startswith("!platform_table_begin"):
                    break
            annot = pd.read_csv(fh, sep="\t", comment="!", low_memory=False)
        symbols = annot.set_index("ID")["Gene symbol"].dropna().astype(str)
        symbols = symbols[~symbols.str.contains("///")]  # drop multi-gene probes
        return symbols
    except Exception as exc:
        print(f"  WARNING: GPL96 annotation unavailable ({exc}); keeping probe IDs as features.")
        return None


def remove_duplicates(z: pd.DataFrame, cohorts: pd.Series, threshold: float) -> Tuple[pd.DataFrame, List[Tuple[str, str, float]]]:
    """Drop samples whose standardised profile nearly matches one in another cohort."""
    values = z.to_numpy()
    values = (values - values.mean(1, keepdims=True)) / (values.std(1, keepdims=True) + 1e-8)
    corr = values @ values.T / values.shape[1]
    ids = list(z.index)
    drop, pairs = set(), []
    for i in range(len(ids)):
        if ids[i] in drop:
            continue
        for j in range(i + 1, len(ids)):
            if ids[j] in drop or cohorts.iloc[i] == cohorts.iloc[j]:
                continue
            if corr[i, j] >= threshold:
                drop.add(ids[j])
                pairs.append((ids[i], ids[j], float(corr[i, j])))
    return z.drop(index=sorted(drop)), pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/geo_tnbc")
    parser.add_argument("--cohorts", nargs="+", default=DEFAULT_COHORTS)
    parser.add_argument("--dup-threshold", type=float, default=0.80)
    parser.add_argument("--min-samples", type=int, default=80)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    raw_dir = os.path.join(args.root, "raw")
    out_dir = os.path.join(args.root, "processed")
    os.makedirs(out_dir, exist_ok=True)

    expected = [os.path.join(out_dir, f"combined_325_genes_{n}.csv") for n in TOP_N]
    expected.append(os.path.join(out_dir, "labels_pcr_rd.csv"))
    if not args.force and all(os.path.exists(p) for p in expected):
        print("Processed GEO TNBC files already exist; use --force to rebuild.")
        return

    print("Preparing GEO TNBC cohorts:", " ".join(args.cohorts))
    exprs, labels, report = [], [], {"cohorts": {}}
    for gse in args.cohorts:
        expr, lab, info = load_cohort(gse, raw_dir)
        report["cohorts"][gse] = info
        if len(lab) == 0:
            print(f"  WARNING: {gse} produced no TNBC samples with pCR/RD labels; skipping.")
            continue
        exprs.append(expr)
        labels.append(lab)

    if not exprs:
        sys.exit("ERROR: no usable GEO cohorts.")

    common = sorted(set.intersection(*[set(e.columns) for e in exprs]))
    common = [p for p in common if not p.startswith("AFFX")]
    print(f"Probes shared by all cohorts: {len(common)}")
    exprs = [e[common] for e in exprs]
    labels_df = pd.concat(labels)

    # Per-cohort standardisation (each cohort has its own normalisation pipeline).
    z_parts = []
    for e in exprs:
        e = e.apply(lambda col: col.fillna(col.median()))
        z_parts.append((e - e.mean()) / (e.std(ddof=0) + 1e-6))
    z = pd.concat(z_parts).fillna(0.0)

    symbols = load_gpl96_symbols(raw_dir)
    if symbols is not None:
        mapped = [p for p in z.columns if p in symbols.index]
        raw_all = pd.concat(exprs)
        var = raw_all[mapped].var()
        best = (pd.DataFrame({"probe": mapped, "symbol": symbols.loc[mapped].values, "var": var.loc[mapped].values})
                .sort_values("var", ascending=False).drop_duplicates("symbol"))
        z = z[best["probe"].tolist()]
        z.columns = best["symbol"].tolist()
        print(f"Mapped to {z.shape[1]} unique gene symbols")

    labels_df = labels_df.loc[z.index]
    z, dup_pairs = remove_duplicates(z, labels_df["cohort"], args.dup_threshold)
    labels_df = labels_df.loc[z.index]
    print(f"Cross-cohort duplicates removed: {len(dup_pairs)}")

    n = len(z)
    if n < args.min_samples:
        sys.exit(f"ERROR: only {n} TNBC samples after filtering (< {args.min_samples}). Check prep_report.json.")

    # Unsupervised top-variance gene selection on the pooled, raw-scale data.
    raw_pooled = pd.concat(exprs)
    raw_pooled = raw_pooled.loc[[i for i in z.index]]
    if symbols is not None:
        raw_pooled = raw_pooled[best["probe"].tolist()]
        raw_pooled.columns = best["symbol"].tolist()
    gene_var = raw_pooled.var().sort_values(ascending=False)

    for top_n in TOP_N:
        genes = gene_var.index[: min(top_n, len(gene_var))]
        out = z[genes].copy()
        out.index.name = "sample_id"
        out.round(5).to_csv(os.path.join(out_dir, f"combined_325_genes_{top_n}.csv"))

    lab_out = labels_df[["label"]].copy()
    lab_out.index.name = "sample_id"
    lab_out.to_csv(os.path.join(out_dir, "labels_pcr_rd.csv"))
    batches = labels_df[["cohort"]].copy()
    batches.index.name = "sample_id"
    batches.to_csv(os.path.join(out_dir, "batches.csv"))

    report.update({
        "n_samples": int(n),
        "n_pcr": int(labels_df["label"].sum()),
        "n_rd": int((labels_df["label"] == 0).sum()),
        "n_features_available": int(z.shape[1]),
        "duplicates_removed": [{"kept": a, "dropped": b, "corr": round(c, 4)} for a, b, c in dup_pairs],
        "per_cohort_after_dedup": labels_df["cohort"].value_counts().to_dict(),
    })
    with open(os.path.join(out_dir, "prep_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Done: {n} TNBC samples (pCR={report['n_pcr']}, RD={report['n_rd']}) -> {out_dir}")


if __name__ == "__main__":
    main()
