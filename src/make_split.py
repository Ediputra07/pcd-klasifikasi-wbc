"""Membuat data/split.csv: satu baris per citra (path, label, split).

split: train / val (disisihkan dari Train secara stratified) / testA / testB.
Jalankan sekali, lalu commit-kan ringkasannya (bukan datanya). Semua notebook
membaca split dari CSV ini agar latih/uji identik untuk klasik maupun CNN.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C


def scan(folder: Path, split: str) -> list[dict]:
    rows = []
    for kelas_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        label = kelas_dir.name
        if label not in C.CLASSES:
            print(f"[lewati] kelas tak dikenal: {kelas_dir}")
            continue
        for f in sorted(kelas_dir.iterdir()):
            if f.suffix.lower() in C.IMG_EXT:
                rows.append({"path": str(f.relative_to(C.DATA_DIR)), "label": label, "split": split})
    return rows


def main(data_dir: Path | None = None) -> pd.DataFrame:
    if data_dir is not None:
        C.DATA_DIR = Path(data_dir)
    rows = []
    for split, rel in C.SOURCES.items():
        folder = C.DATA_DIR / rel
        if not folder.is_dir():
            print(f"[peringatan] tidak ditemukan: {folder}")
            continue
        rows += scan(folder, split)
    df = pd.DataFrame(rows)

    tr = df[df.split == "train"]
    _, val_idx = train_test_split(tr.index, test_size=C.VAL_FRAC,
                                  stratify=tr.label, random_state=C.SEED)
    df.loc[val_idx, "split"] = "val"

    out = C.DATA_DIR / "split.csv"
    df.to_csv(out, index=False)
    print(f"Tersimpan: {out}")
    print(pd.crosstab(df.label, df.split, margins=True))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    main(ap.parse_args().data_dir)
