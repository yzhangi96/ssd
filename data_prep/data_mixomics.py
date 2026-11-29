"""Load mixOmics dataset."""
import json
import subprocess
import tarfile
from pathlib import Path

import pandas as pd

from .data_prep_helpers import download_file


MIXOMICS_VERSION = "6.36.0"
MIXOMICS_URL = (
    "https://bioconductor.org/packages/release/bioc/src/contrib/"
    f"mixOmics_{MIXOMICS_VERSION}.tar.gz"
)


def extract_package(tar_path, output_dir, package_name, force=False):
    output_dir = Path(output_dir)
    package_dir = output_dir / package_name
    if package_dir.exists() and not force:
        return package_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(output_dir)
    return package_dir


def r_string(value):
    return json.dumps(str(value))


def ensure_package(data_dir, directory, url, archive_name, package_name, force_download):
    package_root = Path(data_dir) / directory
    tar_path = download_file(
        url,
        package_root / archive_name,
        force=force_download,
        timeout=180,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    return extract_package(
        tar_path,
        package_root / "extracted",
        package_name,
        force=force_download,
    )


def exported_cache_exists(cache_dir):
    return all((cache_dir / name).exists() for name in ("X.csv", "Y.csv"))


def write_mixomics_nutrimouse_cache(data_dir, force_download=False):
    cache_dir = Path(data_dir) / "mixomics_nutrimouse"
    if not force_download and exported_cache_exists(cache_dir):
        return cache_dir

    package_dir = ensure_package(
        data_dir,
        "mixomics",
        MIXOMICS_URL,
        f"mixOmics_{MIXOMICS_VERSION}.tar.gz",
        "mixOmics",
        force_download,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    rdata_path = package_dir / "data" / "nutrimouse.rda"
    script = f"""
load({r_string(rdata_path)})
X <- nutrimouse$gene
Y <- nutrimouse$lipid
write.csv(X, file={r_string(cache_dir / "X.csv")}, row.names=FALSE)
write.csv(Y, file={r_string(cache_dir / "Y.csv")}, row.names=FALSE)
"""
    subprocess.run(["Rscript", "-e", script], check=True)
    return cache_dir


def load_cached_dataset(cache_dir):
    cache_dir = Path(cache_dir)
    X = pd.read_csv(cache_dir / "X.csv").to_numpy(dtype=float)
    Y = pd.read_csv(cache_dir / "Y.csv").to_numpy(dtype=float)
    return X, Y


def load_mixomics_nutrimouse(data_dir, force_download=False):
    cache_dir = write_mixomics_nutrimouse_cache(
        data_dir,
        force_download=force_download,
    )
    X, Y = load_cached_dataset(cache_dir)
    return {"X": X, "Y": Y}
