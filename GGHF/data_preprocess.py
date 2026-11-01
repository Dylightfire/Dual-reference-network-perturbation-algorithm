"""Keep ND, IGT, and T2D. No scaling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_GGHF_DIR = Path(__file__).resolve().parent
_ROOT_DATA = _GGHF_DIR.parent / "data"
_OUTPUT = _GGHF_DIR / "data"
_KEEP = [0, 1, 2]


def process() -> None:
    df_data = pd.read_csv(_ROOT_DATA / "data.csv", index_col=0)
    df_info = pd.read_csv(_ROOT_DATA / "label.csv", index_col=0)
    df_info["label"] = pd.to_numeric(df_info["label"], errors="raise").astype(int)
    df_info = df_info[df_info["label"].isin(_KEEP)]
    df_data = df_data.loc[df_data.index.isin(df_info.index)]
    df_info = df_info.loc[df_data.index]

    counts = {int(key): int(value) for key, value in df_info["label"].value_counts().items()}
    if counts != {0: 18, 1: 41, 2: 39}:
        raise ValueError(f"Discovery cohort should be ND 18, IGT 41, T2D 39; got {counts}")

    print("No scaling.")
    _OUTPUT.mkdir(parents=True, exist_ok=True)
    df_data.index.name = "id"
    df_info.index.name = "id"
    df_data.to_csv(_OUTPUT / "data.csv")
    df_info.to_csv(_OUTPUT / "label.csv")
    print(f"Samples: {len(df_data)}; genes: {df_data.shape[1]}")
    print(f"Wrote: {_OUTPUT / 'data.csv'}, {_OUTPUT / 'label.csv'}")


if __name__ == "__main__":
    process()
