"""z = (d - median) / (MAD + 1e-8), zHd = zH - zD. MAD is not scaled by 1.4826. Not called by the runner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EPS = 1e-8

_DEMO_ROOT = Path(__file__).resolve().parent.parent
_DISTANCE_DIR = _DEMO_ROOT / "GGHF" / "data"
_OUTPUT_DIR = Path(__file__).resolve().parent / "data"


def _gene_name(column: str) -> str:
    name = str(column)
    if name.endswith("_DNB"):
        return name[: -len("_DNB")]
    return name


def robust_z(distance: pd.DataFrame, null: pd.DataFrame) -> pd.DataFrame:
    distance = distance.copy()
    null = null.copy()
    distance.columns = [_gene_name(column) for column in distance.columns]
    null.columns = [_gene_name(column) for column in null.columns]
    columns = [column for column in distance.columns if column in null.columns]
    if not columns:
        raise ValueError("Distance table and LOO null share no genes.")
    distance = distance.loc[:, columns]
    null = null.loc[:, columns]
    median = null.median(axis=0)
    mad = (null - median).abs().median(axis=0)
    return (distance - median) / (mad + EPS)


def process() -> None:
    distance_nd = pd.read_csv(_DISTANCE_DIR / "distance_to_ND_result.csv", index_col=0)
    distance_t2d = pd.read_csv(_DISTANCE_DIR / "distance_to_T2D_result.csv", index_col=0)
    null_nd = pd.read_csv(_DISTANCE_DIR / "distance_ref_ND_loo_result.csv", index_col=0)
    null_t2d = pd.read_csv(_DISTANCE_DIR / "distance_ref_T2D_loo_result.csv", index_col=0)
    z_h = robust_z(distance_nd, null_nd)
    z_d = robust_z(distance_t2d, null_t2d)
    z_h, z_d = z_h.align(z_d, join="inner", axis=1)
    z_hd = z_h - z_d
    for frame in (z_h, z_d, z_hd):
        frame.index.name = "id"

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    z_h.to_csv(_OUTPUT_DIR / "zH.csv")
    z_d.to_csv(_OUTPUT_DIR / "zD.csv")
    z_hd.to_csv(_OUTPUT_DIR / "zHd.csv")
    print(f"Test samples: {len(z_h)}; genes: {z_h.shape[1]}")
    print(f"Wrote: {_OUTPUT_DIR / 'zH.csv'}, zD.csv, zHd.csv")


if __name__ == "__main__":
    process()
