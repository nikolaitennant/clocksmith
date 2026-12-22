"""Convert the GEO matrices for EarlyBird and PeterPan without pooling samples.

Download the raw supplementary files from the accession pages into one folder.
Run python examples/prepare_public.py FOLDER. Input digests and sample labels
are pinned here so a changed release cannot silently remap any sample.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import re
import tarfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

MOLE = "GSE152886_raw_data.csv.gz"
WORM = "GSE208154_RAW.tar"
DIGESTS = {
    MOLE: "ca6a76c272cbaa87d2338510e4f64497e04a535fd157007e8b1c271cd23374d3",
    WORM: "59bb523f82d655b4aa0e1ab39790350775bc1e945c4dd404f881698aed44b37e",
}


def mole_rat(path: Path) -> ad.AnnData:
    """Read tab-separated genes by cells with a header missing the gene field."""
    ages = {"1J": "young", "5J": "young", "6J": "young", "2V": "aged", "3V": "aged", "4V": "aged"}
    matrices, genes = [], []
    with gzip.open(path, "rt") as stream:
        names = stream.readline().strip().split("\t")
        for block in pd.read_csv(
            stream, sep="\t", header=None, keep_default_na=False, index_col=0, chunksize=256
        ):
            if block.shape[1] != len(names):
                raise ValueError("Unexpected number of animal barcodes")
            genes.extend(block.index)
            matrices.append(sparse.csr_matrix(block.to_numpy(dtype=np.float32)))
    obs = pd.DataFrame(index=names)
    obs["animal"] = obs.index.str.split("_").str[0]
    if set(obs.animal) != set(ages):
        raise ValueError("Unexpected animal labels. Compare GSM4629055 through GSM4629060.")
    obs["age"] = obs.animal.map(ages)
    return ad.AnnData(sparse.vstack(matrices).T.tocsr(), obs=obs, var=pd.DataFrame(index=genes))


def worm(path: Path) -> ad.AnnData:
    """Read each replicate separately. Day 15 has a single replicate and is excluded."""
    batches = []
    with tarfile.open(path) as archive:
        for entry in archive.getnames():
            match = re.fullmatch(r"(GSM[0-9]+)_matrix_TC2_d(1|3|5|8|11)_([12])\.mtx\.gz", entry)
            if not match:
                continue
            gsm, day, series = match.groups()

            def read(part: str, filename: str = entry) -> gzip.GzipFile:
                name = filename.replace("_matrix_", f"_{part}_")
                if part != "matrix":
                    name = name.replace(".mtx.", ".tsv.")
                member = archive.extractfile(name)
                if member is None:
                    raise ValueError(name)
                return gzip.GzipFile(fileobj=member)

            with read("features") as f:
                genes = pd.read_csv(f, sep="\t", header=None, dtype=str, keep_default_na=False)[
                    0
                ].tolist()
            with read("barcodes") as f:
                cells = pd.read_csv(f, sep="\t", header=None, dtype=str, keep_default_na=False)[
                    0
                ].tolist()
            with read("matrix") as f:
                counts = mmread(f).T.tocsr().astype(np.float32)
            obs = pd.DataFrame(
                {"age": int(day), "series": series, "library": gsm},
                index=[f"{gsm}_{cell}" for cell in cells],
            )
            batches.append(ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=genes)))
    if len(batches) != 10 or any(not b.var_names.equals(batches[0].var_names) for b in batches):
        raise ValueError("Expected ten libraries on one feature panel")
    return ad.concat(batches)


def prepare(folder: Path) -> None:
    """Verify source bytes, count validity, identifiers and labels before writing."""
    for name, converter, output in [(MOLE, mole_rat, "peterpan"), (WORM, worm, "earlybird")]:
        source = folder / name
        target = folder / f"{output}.h5ad"
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[name]:
                raise ValueError(f"Check the GEO download for {name}")
        if target.exists():
            raise FileExistsError(target)
        cells = converter(source)
        if not cells.obs_names.is_unique or not cells.var_names.is_unique:
            raise ValueError("Nonunique barcodes or genes. Review the source.")
        if not np.isfinite(cells.X.data).all() or (cells.X.data < 0).any():
            raise ValueError("Expected finite nonnegative expression")
        cells.uns["source_sha256"] = DIGESTS[name]
        logging.info("%s %s %s", name, cells.shape, cells.obs.age.value_counts().to_dict())
        cells.write_h5ad(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    logging.basicConfig(level=logging.INFO)
    prepare(parser.parse_args().folder)
