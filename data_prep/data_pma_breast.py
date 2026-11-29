"""Load PMA breast dataset."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .data_prep_helpers import download_file


URL = "https://tibshirani.su.domains/PMA/breastdata.rda"


def load_pma_breast(data_dir, force_download=False):
    path = download_file(URL, Path(data_dir) / "breastdata.rda", force=force_download)
    script = r"""
args <- commandArgs(trailingOnly = TRUE)
env <- new.env(parent = emptyenv())
load(args[[1]], envir = env)
dna <- as.matrix(env$breastdata$dna)
rna <- as.matrix(env$breastdata$rna)
stopifnot(identical(dim(dna), c(2149L, 89L)),
          identical(dim(rna), c(19672L, 89L)))
write.table(t(dna), args[[2]], sep = "\t", row.names = FALSE, col.names = FALSE, quote = FALSE)
write.table(t(rna), args[[3]], sep = "\t", row.names = FALSE, col.names = FALSE, quote = FALSE)
"""
    with TemporaryDirectory() as directory:
        dna, rna = (Path(directory) / name for name in ("dna.tsv", "rna.tsv"))
        subprocess.run(["Rscript", "-e", script, str(path), str(dna), str(rna)], check=True)
        x = np.loadtxt(dna, delimiter="\t")
        expression = np.loadtxt(rna, delimiter="\t")

    selected = np.argsort(-np.var(expression, axis=0, ddof=1), kind="stable")[:20]
    return {"X": x, "Y": expression[:, selected]}
