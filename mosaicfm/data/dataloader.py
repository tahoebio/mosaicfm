# Copyright (C) Vevo Therapeutics 2024-2025. All rights reserved.
import contextlib
from collections.abc import MutableSequence
from typing import Any, Dict, List, Optional

import h5py
import numpy as np
import torch
from composer.core.data_spec import DataSpec
from datasets import Dataset
from omegaconf import DictConfig
from streaming import Stream, StreamingDataLoader, StreamingDataset

from mosaicfm.data import DataCollator
from mosaicfm.tokenizer import GeneVocab


def build_streams(streams: dict[str, Any]) -> List[Stream]:
    """Builds a list of streams from a dictionary.

    Args:
        streams (dict[str, Any]): A dictionary of stream configurations.
    Returns:
        List[Stream]: A list of StreamingDataset.Stream objects.
    """
    return [Stream(**stream) for stream in streams.values()]


def build_dataloader(
    vocab: GeneVocab,
    loader_cfg: DictConfig,
    collator_cfg: DictConfig,
    device_batch_size: int,
) -> DataSpec:
    """Builds a dataloader from a config."""
    dataset_cfg = loader_cfg.dataset
    streams = dataset_cfg.get("streams")

    if streams:
        streams = build_streams(streams)
        remote, local = None, None
    else:
        remote, local = dataset_cfg.remote, dataset_cfg.local

    dataset = StreamingDataset(
        remote=remote,
        local=local,
        streams=streams,
        download_timeout=dataset_cfg.get("download_timeout", 300),
        allow_unsafe_types=dataset_cfg.get("allow_unsafe_types", True),
        shuffle=dataset_cfg.shuffle,
        predownload=dataset_cfg.get("predownload"),
        shuffle_seed=dataset_cfg.get("shuffle_seed"),
        num_canonical_nodes=dataset_cfg.get("num_canonical_nodes", 2),
        cache_limit=dataset_cfg.get("cache_limit"),
        batch_size=device_batch_size,
    )
    if isinstance(collator_cfg.mlm_probability, MutableSequence):
        mlm_probability = list(collator_cfg.mlm_probability)
    else:
        mlm_probability = collator_cfg.mlm_probability

    collate_fn = DataCollator(
        vocab=vocab,
        drug_to_id_path=collator_cfg.get("drug_to_id_path", None),
        do_padding=collator_cfg.get("do_padding", True),
        unexp_padding=loader_cfg.get("unexp_padding", False),
        pad_token_id=collator_cfg.pad_token_id,
        pad_value=collator_cfg.pad_value,
        do_mlm=collator_cfg.get("do_mlm", True),
        do_binning=collator_cfg.get("do_binning", True),
        log_transform=collator_cfg.get("log_transform", False),
        target_sum=collator_cfg.get("target_sum", 10000),
        mlm_probability=mlm_probability,
        mask_value=collator_cfg.mask_value,
        max_length=collator_cfg.max_length,
        sampling=collator_cfg.sampling,
        data_style=collator_cfg.data_style,
        num_bins=collator_cfg.get("num_bins", 51),
        right_binning=collator_cfg.get("right_binning", False),
        keep_first_n_tokens=collator_cfg.get("keep_first_n_tokens", 1),
        use_chem_token=collator_cfg.get("use_chem_token", False),
    )

    data_loader = StreamingDataLoader(
        dataset,
        batch_size=device_batch_size,
        collate_fn=collate_fn,
        drop_last=loader_cfg.get("drop_last", False),
        num_workers=loader_cfg.get("num_workers", 8),
        pin_memory=loader_cfg.get("pin_memory", True),
        prefetch_factor=loader_cfg.get("prefetch_factor", 48),
        persistent_workers=loader_cfg.get("persistent_workers", True),
    )
    return DataSpec(dataloader=data_loader)


def build_perturbation_dataloader(
    loader_cfg: DictConfig,
    device_batch_size: int,
    isTrain: bool,
) -> DataSpec:
    """Builds a dataloader from a config for perturbation task.

    Args:
        loader_cfg (DictConfig): An omegaconf dictionary used to configure the loader.
        device_batch_size (int): The size of the batches (number of examples)
            that the dataloader will produce.
    """

    data_path = loader_cfg.get("dataset")["local"]
    max_len = loader_cfg.get("max_len")

    dataset = Dataset.load_from_disk(data_path)

    def collate_fn(examples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        genes = torch.stack([example["genes"] for example in examples])
        n_genes = len(genes[0])
        expressions_ctrls = torch.stack(
            [example["expressions_ctrl"] for example in examples],
        )
        expressions_perturbeds = torch.stack(
            [example["expressions_perturbed"] for example in examples],
        )
        perturb_flags = torch.stack([example["perturb_flag"] for example in examples])
        perturb_names = [example["perturb_name"] for example in examples]
        de_flags = torch.stack([example["de_flag"] for example in examples])

        # Randomly sample if sequence is longer than max_seq_len
        indices = (
            torch.randperm(n_genes)[:max_len] if isTrain else torch.arange(n_genes)
        )

        return {
            "genes": genes[:, indices],
            "expressions_ctrl": expressions_ctrls[:, indices],
            "expressions_perturbed": expressions_perturbeds[:, indices],
            "perturb_flags": perturb_flags[:, indices],
            "perturb_names": perturb_names,
            "de_flags": de_flags[:, indices],
        }

    data_loader = StreamingDataLoader(
        dataset,
        batch_size=device_batch_size,
        collate_fn=collate_fn,
    )

    return data_loader


class H5CSR:
    """Minimal CSR reader for an .h5ad file (HDF5) storing /X as CSR:

    /X/indptr : int64 [n_rows+1]   /X/indices: int32|int64 [nnz]   /X/data   :
    float [nnz] Optionally /X/shape exists (or in attrs) for (n_rows, n_cols).
    """

    def __init__(
        self,
        h5ad_path: str,
        group: str = "X",
        rdcc_nbytes: int = 64 * 1024 * 1024,
    ):
        self._path = h5ad_path
        self._group = group
        self._h5 = h5py.File(h5ad_path, "r", rdcc_nbytes=int(rdcc_nbytes), rdcc_w0=0.75)
        if group not in self._h5:
            raise KeyError(
                f"Group '{group}' not found. Top-level: {list(self._h5.keys())}",
            )
        g = self._h5[group]
        for key in ("indptr", "indices", "data"):
            if key not in g:
                raise ValueError(
                    f"Group '{group}' must contain datasets: indptr, indices, data",
                )
        self.indptr = g["indptr"]
        self.indices = g["indices"]
        self.data = g["data"]

        # rows from indptr length
        self.n_rows = int(self.indptr.shape[0]) - 1

        # try to read shape for optional n_cols/orientation info
        self.n_cols: Optional[int] = None
        if "shape" in g:
            s = tuple(map(int, g["shape"][...]))
            if len(s) == 2:  # noqa: PLR2004
                self.n_cols = s[1]
        elif "shape" in g.attrs:
            s = tuple(map(int, g.attrs["shape"]))
            if len(s) == 2:  # noqa: PLR2004
                self.n_cols = s[1]

    def __len__(self) -> int:
        return self.n_rows

    def getrow(self, i: int):
        """Return (cols, vals) for row i."""
        if not (0 <= i < self.n_rows):
            raise IndexError(i)
        start = int(self.indptr[i])
        end = int(self.indptr[i + 1])
        cols = self.indices[start:end][()]  # small read → NumPy array
        vals = self.data[start:end][()]
        return cols, vals

    def close(self):
        with contextlib.suppress(Exception):
            self._h5.close()

    def __del__(self):
        self.close()


class CountDataset(torch.utils.data.Dataset):
    """Simple dataset that streams rows from an .h5ad on disk using the
    H5CSR.getrow(idx) API.

    Returns a dict per sample with:
      - "id": int index
      - "genes": LongTensor [nnz (+1 if CLS)]
      - "expressions": FloatTensor [nnz (+1 if CLS)]
    """

    def __init__(
        self,
        h5ad_path: str,
        gene_ids: np.ndarray,  # length == n_genes, aligned to X columns
        *,
        group: str = "X",
        add_cls_token: bool = True,
        cls_token_id: Optional[int] = None,
        pad_value: Optional[float] = None,
        rdcc_nbytes: int = 64 * 1024 * 1024,
    ):
        self.mat = H5CSR(h5ad_path, group=group, rdcc_nbytes=rdcc_nbytes)
        self.gene_ids = np.asarray(gene_ids, dtype=np.int64)

        # (Optional) quick sanity: if n_cols known, check alignment length
        if self.mat.n_cols is not None and self.mat.n_cols != self.gene_ids.shape[0]:
            raise ValueError(
                f"gene_ids length {self.gene_ids.shape[0]} != matrix n_genes {self.mat.n_cols}",
            )

        self.add_cls_token = add_cls_token
        if self.add_cls_token:
            if cls_token_id is None or pad_value is None:
                raise ValueError(
                    "cls_token_id and pad_value are required when add_cls_token=True",
                )
            self.cls_token_id = int(cls_token_id)
            self.pad_value = float(pad_value)

    def __len__(self) -> int:
        return len(self.mat)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cols, vals = self.mat.getrow(idx)
        genes = self.gene_ids[cols]
        if self.add_cls_token:
            genes = np.insert(genes, 0, self.cls_token_id)
            vals = np.insert(vals, 0, self.pad_value)
        return {
            "id": idx,
            "genes": torch.as_tensor(genes, dtype=torch.long),
            "expressions": torch.as_tensor(vals, dtype=torch.float32),
        }

    def close(self):
        self.mat.close()

    def __del__(self):
        self.close()
