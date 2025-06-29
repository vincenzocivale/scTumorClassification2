import scanpy as sc
import pandas as pd
import numpy as np
from anndata import AnnData
import src.config as config
def filter_cells_and_genes(adata: AnnData, min_genes: int, min_cells: int):
    initial_cells = adata.n_obs
    initial_genes = adata.n_vars
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    removed_cells = initial_cells - adata.n_obs
    removed_genes = initial_genes - adata.n_vars
    print(f"Removed {removed_cells} cells and {removed_genes} genes during filtering.")
    return adata

def load_gene_list(path: str):
    gene_list = pd.read_csv(path, header=None).squeeze().dropna().astype(str).tolist()
    return gene_list

def pad_and_reorder_genes(X_df: pd.DataFrame, gene_list: list):
    missing_genes = list(set(gene_list) - set(X_df.columns))
    if missing_genes:
        padding = pd.DataFrame(0, index=X_df.index, columns=missing_genes)
        X_df = pd.concat([X_df, padding], axis=1)
    X_df = X_df[gene_list]
    return X_df, missing_genes

def build_var_dataframe(columns, missing_genes):
    var = pd.DataFrame(index=columns)
    var['padded'] = var.index.isin(missing_genes).astype(int)
    return var
def preprocess_anndata(adata: AnnData, min_genes: int = 200, min_cells: int = 0) -> AnnData:
    """Filter AnnData and select/pad genes from gene list in config.GENE_CSV_PATH."""

    # Step 1: Filter cells and genes
    adata = filter_cells_and_genes(adata, min_genes=min_genes, min_cells=min_cells)

    # Step 2: Load gene list
    gene_list = load_gene_list(config.GENE_CSV_PATH)

    # Step 3: Create DataFrame from AnnData matrix
    X_df = pd.DataFrame(
        adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X,
        index=adata.obs_names,
        columns=adata.var_names
    )

    # Step 4: Pad and reorder genes
    X_df, missing_genes = pad_and_reorder_genes(X_df, gene_list)

    # Step 5: Build var dataframe
    var = build_var_dataframe(X_df.columns, missing_genes)

    # Step 6: Create new AnnData
    adata_new = AnnData(X=X_df.values, obs=adata.obs.copy(), var=var)

    print(f"Processed AnnData: {adata_new.n_obs} cells, {adata_new.n_vars} genes")

    return adata_new
