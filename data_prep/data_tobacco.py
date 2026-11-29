"""Load and prep tobacco data."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data_prep_helpers import download_file


# Workbook IDs and cache filenames from Mendeley dataset 9z7dgdtggk, version 1, used in this paper.
MENDELEY_FILES_URL = "https://data.mendeley.com/public-files/datasets/9z7dgdtggk/files"
TOBACCO_WORKBOOKS = (
    ("2211b70d-8075-4ece-8fca-e444c45e1b8f", "13-Chemical-Components-data-auTyGX.xlsx"),
    ("3054effe-27b1-4fdb-8058-3ecae09582cd", "Raw-nir-spectra-data-B9Y2sV.xlsx"),
)


def download_tobacco_files(data_dir, force_download=False):
    data_dir = Path(data_dir) / "tobacco_nir"
    return tuple(
        download_file(
            f"{MENDELEY_FILES_URL}/{file_id}/file_downloaded",
            data_dir / filename,
            force=force_download,
            timeout=180,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        for file_id, filename in TOBACCO_WORKBOOKS
    )


def load_tobacco_nir(data_dir, force_download=False):
    chem_path, spectra_path = download_tobacco_files(
        data_dir,
        force_download=force_download,
    )

    chem = pd.read_excel(chem_path)
    spectra = pd.read_excel(spectra_path)

    sample_col = spectra.columns[0]
    chem_sample_col = chem.columns[0]
    metadata_cols = set(spectra.columns[:4])
    feature_cols = [col for col in spectra.columns if col not in metadata_cols]
    target_cols = list(chem.columns[1:])

    x = spectra[[sample_col, *feature_cols]].copy()
    y = chem[[chem_sample_col, *target_cols]].copy()
    x = x.rename(columns={sample_col: "sample_id"})
    y = y.rename(columns={chem_sample_col: "sample_id"})
    merged = x.merge(y, on="sample_id", how="inner", validate="one_to_one")

    X = merged.loc[:, feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    Y = merged.loc[:, target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    return {"X": X[keep], "Y": Y[keep]}
