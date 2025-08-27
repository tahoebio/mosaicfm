# Copyright (C) Vevo Therapeutics 2024-2025. All rights reserved.

from typing import Dict, Optional

import numpy as np
import torch
from anndata import AnnData
from omegaconf import DictConfig
from scipy.sparse import csc_matrix, csr_matrix
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from mosaicfm.data import CountDataset, DataCollator
from mosaicfm.model import SCGPTModel
from mosaicfm.tokenizer import GeneVocab

# Map precision string -> torch dtype
_DTYPE_FROM_STRING: Dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "amp_bf16": torch.bfloat16,
    "amp_fp16": torch.float16,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def get_batch_embeddings(
    adata: AnnData,
    model: SCGPTModel,
    vocab: GeneVocab,
    model_cfg: DictConfig,
    collator_cfg: DictConfig,
    gene_ids: Optional[np.ndarray] = None,
    batch_size: int = 8,
    num_workers: int = 8,
    max_length: Optional[int] = None,
    return_gene_embeddings: bool = False,
    *,
    # ---- New optional knobs for h5-backed streaming ----
    use_h5_backed: bool = False,
    h5ad_path: Optional[str] = None,
    h5_group: str = "X",
    h5_rdcc_nbytes: int = 64 * 1024 * 1024,
):
    """Backward-compatible cell embedding function with optional .h5ad-backed
    streaming.

    When `use_h5_backed=True`, we avoid constructing/reading `adata.X` and instead
    stream rows directly from the HDF5 CSR datasets (/X/indptr, /X/indices, /X/data).
    Falls back to the original in-memory CSR path otherwise.
    """
    # ---- Resolve gene_ids (unchanged) ----
    if gene_ids is None:
        gene_ids = np.array(adata.var["id_in_vocab"])
        assert np.all(gene_ids >= 0), "adata.var['id_in_vocab'] must be non-negative"

    if max_length is None:
        max_length = int(gene_ids.shape[0])

    # ---- Build Dataset (h5-backed if requested and path available) ----
    dataset = None
    if use_h5_backed:
        # Prefer explicit path; otherwise try AnnData filename
        h5_path = h5ad_path
        if h5_path is None:
            # AnnData.filename is either str or None
            h5_path = getattr(adata, "filename", None)
        if h5_path:
            # H5-backed CountDataset (no adata.X access)
            dataset = CountDataset(
                gene_ids=gene_ids,
                cls_token_id=vocab["<cls>"],
                pad_value=collator_cfg["pad_value"],
                h5ad_path=h5_path,
                group=h5_group,
                rdcc_nbytes=int(h5_rdcc_nbytes),
            )
        else:
            # No path available → fallback to legacy path below
            pass

    if dataset is None:
        # ---- Legacy in-memory path (unchanged) ----
        count_matrix = adata.X
        if isinstance(count_matrix, np.ndarray):
            count_matrix = csr_matrix(count_matrix)
        elif isinstance(count_matrix, csc_matrix):
            count_matrix = count_matrix.tocsr()
        elif hasattr(count_matrix, "to_memory"):
            count_matrix = count_matrix.to_memory().tocsr()

        dataset = CountDataset(
            count_matrix=count_matrix,
            gene_ids=gene_ids,
            cls_token_id=vocab["<cls>"],
            pad_value=collator_cfg["pad_value"],
        )

    # ---- Collator (unchanged) ----
    collate_fn = DataCollator(
        vocab=vocab,
        drug_to_id_path=collator_cfg.get("drug_to_id_path", None),
        do_padding=collator_cfg.get("do_padding", True),
        unexp_padding=False,  # no random padding at inference
        pad_token_id=collator_cfg.pad_token_id,
        pad_value=collator_cfg.pad_value,
        do_mlm=False,  # no masking at inference
        do_binning=collator_cfg.get("do_binning", True),
        log_transform=collator_cfg.get("log_transform", False),
        target_sum=collator_cfg.get("target_sum"),
        mlm_probability=collator_cfg.mlm_probability,  # not used
        mask_value=collator_cfg.mask_value,
        max_length=max_length,
        sampling=collator_cfg.sampling,  # keep on if max_length < #genes
        data_style="pcpt",
        num_bins=collator_cfg.get("num_bins", 51),
        right_binning=collator_cfg.get("right_binning", False),
        keep_first_n_tokens=collator_cfg.get("keep_first_n_tokens", 1),
        use_chem_token=collator_cfg.get("use_chem_token", False),
    )

    # ---- DataLoader (unchanged defaults; small tweak for HDF5 safety) ----
    persistent = not (use_h5_backed)
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=48,
        persistent_workers=persistent,
    )

    device = next(model.parameters()).device
    cell_embeddings = np.zeros((len(dataset), model_cfg["d_model"]), dtype=np.float32)

    if return_gene_embeddings:
        gene_embeddings = torch.zeros(
            len(vocab),
            model_cfg["d_model"],
            dtype=torch.float32,
            device=device,
        )
        gene_embedding_counts = torch.zeros(
            len(vocab),
            dtype=torch.float32,
            device=device,
        )

    dtype = _DTYPE_FROM_STRING[model_cfg["precision"]]

    with torch.no_grad(), torch.amp.autocast(
        enabled=True,
        dtype=dtype,
        device_type=device.type,
    ):
        count = 0
        pbar = tqdm(total=len(dataset), desc="Embedding cells")
        for batch in data_loader:
            input_gene_ids = batch["gene"].to(device)  # collator output
            src_key_padding_mask = ~input_gene_ids.eq(collator_cfg["pad_token_id"])
            embeddings = model._encode(
                src=input_gene_ids,
                values=batch["expr"].to(device),
                src_key_padding_mask=src_key_padding_mask,
            )

            if return_gene_embeddings:
                flat_gene_ids = input_gene_ids.view(-1)
                flat_embeddings = embeddings.view(-1, embeddings.shape[-1])
                valid = flat_gene_ids != collator_cfg["pad_token_id"]
                flat_gene_ids = flat_gene_ids[valid]
                flat_embeddings = flat_embeddings[valid].to(gene_embeddings.dtype)
                gene_embeddings.index_add_(0, flat_gene_ids, flat_embeddings)
                gene_embedding_counts.index_add_(
                    0,
                    flat_gene_ids,
                    torch.ones_like(flat_gene_ids, dtype=torch.float32),
                )

            cls_embeddings = embeddings[:, 0, :]
            if not isinstance(cls_embeddings, np.ndarray):
                cls_embeddings = cls_embeddings.to("cpu").to(torch.float32).numpy()
            n = len(embeddings)
            cell_embeddings[count : count + n] = cls_embeddings
            count += n
            pbar.update(n)

    # L2-normalize cell embeddings (unchanged)
    cell_embeddings = cell_embeddings / np.linalg.norm(
        cell_embeddings,
        axis=1,
        keepdims=True,
    )

    if return_gene_embeddings:
        gene_embeddings = gene_embeddings.to("cpu").numpy()
        gene_embedding_counts = gene_embedding_counts.to("cpu").numpy()
        gene_embedding_counts = np.expand_dims(gene_embedding_counts, axis=1)
        gene_embeddings = np.divide(
            gene_embeddings,
            gene_embedding_counts,
            out=np.ones_like(gene_embeddings) * np.nan,
            where=gene_embedding_counts != 0,
        )
        # Reorder to match vocab indices
        gene2idx = vocab.get_stoi()
        all_gene_ids = np.array(list(gene2idx.values()))
        gene_embeddings = gene_embeddings[all_gene_ids, :]
        return cell_embeddings, gene_embeddings
    else:
        return cell_embeddings
