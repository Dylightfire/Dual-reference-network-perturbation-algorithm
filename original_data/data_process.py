"""CPM, then log2(CPM+1); keep the 8000 highest-variance genes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_THRESHOLD = 0.5
CPM_THRESHOLD = 1
TOP_VARIANCE_GENES = 8000

_SCRIPT_DIR = Path(__file__).resolve().parent
_DATA_OUT = _SCRIPT_DIR.parent / "data"
_EXPR_CANDIDATES = [
    _SCRIPT_DIR / "GSE164416_DP_htseq_counts.txt",
    _SCRIPT_DIR / "GSE164416_DP_htseq_counts.txt.gz",
]
_LABEL_PATH = _SCRIPT_DIR / "label.xlsx"


def _load_and_align_labels(
    data: pd.DataFrame, label_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_excel(label_path)
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    if "label" not in lower:
        raise ValueError(f"label.xlsx must contain a label column. Current columns: {list(df.columns)}")
    lab_col = lower["label"]

    id_col = None
    for key in ("id", "sample_id", "sample", "gsm"):
        if key in lower and lower[key] != lab_col:
            id_col = lower[key]
            break
    if id_col is None:
        for column in df.columns:
            if column != lab_col:
                id_col = column
                break
    if id_col is None:
        raise ValueError("label.xlsx must contain a sample ID column.")

    lab = df[[id_col, lab_col]].copy()
    lab[id_col] = lab[id_col].astype(str).str.strip()
    lab = lab.drop_duplicates(subset=[id_col], keep="last").set_index(id_col)
    lab = lab.rename(columns={lab_col: "label"})[["label"]]
    lab.index.name = "id"

    data = data.copy()
    data.index = data.index.astype(str).str.strip()
    lab = lab.reindex(data.index)
    if lab["label"].isna().any():
        missing = lab.index[lab["label"].isna()].tolist()[:25]
        raise ValueError(f"Samples in the expression matrix have no label, e.g. {missing}")
    lab["label"] = pd.to_numeric(lab["label"], errors="coerce")
    if lab["label"].isna().any():
        raise ValueError("The label column contains non-numeric values")
    return data, lab


def _load_expression_matrix() -> pd.DataFrame:
    expr_path = next((path for path in _EXPR_CANDIDATES if path.exists()), None)
    if expr_path is None:
        raise FileNotFoundError(
            "GSE164416_DP_htseq_counts.txt not found. Place it in original_data/."
        )
    expr = pd.read_csv(expr_path, sep="\t", index_col=0)
    return expr.apply(pd.to_numeric, errors="coerce")


def _filter_low_expression(cpm: pd.DataFrame) -> pd.DataFrame:
    min_samples = cpm.shape[1] * SAMPLE_THRESHOLD
    keep = (cpm > CPM_THRESHOLD).sum(axis=1) >= min_samples
    return cpm.loc[keep]


def _select_top_variance_genes(expr_log: pd.DataFrame) -> pd.DataFrame:
    n_keep = min(TOP_VARIANCE_GENES, expr_log.shape[0])
    top_genes = expr_log.var(axis=1, ddof=0).nlargest(n_keep).index
    return expr_log.loc[top_genes]


def process() -> None:
    expr = _load_expression_matrix()
    cpm = expr.div(expr.sum(axis=0), axis=1) * 1e6
    cpm_filtered = _filter_low_expression(cpm)
    expr_log = np.log2(cpm_filtered + 1)
    expr_log = _select_top_variance_genes(expr_log)
    print(
        f"Genes after low-expression filter: {cpm_filtered.shape[0]}; "
        f"after variance filter: {expr_log.shape[0]}"
    )

    data = expr_log.T
    if not _LABEL_PATH.exists():
        raise FileNotFoundError(f"Label file not found: {_LABEL_PATH}")
    data, label_df = _load_and_align_labels(data, _LABEL_PATH)

    _DATA_OUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(_DATA_OUT / "data.csv")
    label_df.to_csv(_DATA_OUT / "label.csv")
    print(f"Samples: {len(data)}; genes: {data.shape[1]}")
    print(f"Wrote: {_DATA_OUT / 'data.csv'}, {_DATA_OUT / 'label.csv'}")


if __name__ == "__main__":
    process()
