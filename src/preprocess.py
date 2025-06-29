"""
Preprocessing utilities for scFoundation

Simple functions to preprocess AnnData objects for scFoundation inference.
"""

import numpy as np
import pandas as pd
import scanpy as sc
from typing import Tuple, Optional, List
from scipy.sparse import issparse


def preprocess_anndata(
    adata,
    use_raw: bool = True,
    gene_column: str = 'feature_name',
    min_cells: int = 0,
    min_genes: int = 0
):
    """
    Preprocess AnnData object for scFoundation inference.
    
    Args:
        adata: AnnData object
        use_raw: Whether to use adata.raw
        gene_column: Column name for gene symbols in var
        min_cells: Minimum cells expressing a gene
        min_genes: Minimum genes expressed in a cell
        
    Returns:
        Preprocessed AnnData object
    """
    # Make a copy to avoid modifying original
    if adata.isbacked:
        adata_proc = adata.to_memory()
    else:
        adata_proc = adata.copy()
    
    # Use raw data if available
    if use_raw and adata_proc.raw is not None:
        # Move raw to main
        adata_proc.X = adata_proc.raw.X.copy()
        adata_proc.var = adata_proc.raw.var.copy()
        adata_proc.var_names = adata_proc.raw.var_names.copy()
    
    # Filter cells and genes if specified
    if min_genes > 0:
        sc.pp.filter_cells(adata_proc, min_genes=min_genes)
    
    if min_cells > 0:
        sc.pp.filter_genes(adata_proc, min_cells=min_cells)
    
    return adata_proc


def extract_expression_matrix(
    adata, 
    gene_column: str = 'feature_name'
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extract expression matrix and cell IDs from AnnData.
    
    Args:
        adata: AnnData object
        gene_column: Column for gene symbols
        
    Returns:
        Expression DataFrame and list of cell IDs
    """
    # Get expression matrix
    if hasattr(adata.X, 'toarray'):
        X = adata.X.toarray()
    else:
        X = adata.X.copy()
    
    # Get gene names
    if gene_column in adata.var.columns:
        gene_names = adata.var[gene_column].tolist()
    else:
        gene_names = adata.var_names.tolist()
    
    # Create DataFrame
    expression_df = pd.DataFrame(
        X, 
        index=adata.obs_names, 
        columns=gene_names
    )
    
    cell_ids = adata.obs_names.tolist()
    
    return expression_df, cell_ids


def align_genes_to_scfoundation(
    expression_df: pd.DataFrame,
    gene_list: List[str]
) -> pd.DataFrame:
    """
    Align genes to scFoundation gene list (19264 genes).
    
    Args:
        expression_df: Expression DataFrame with genes as columns
        gene_list: scFoundation gene list
        
    Returns:
        Aligned DataFrame with exactly 19264 genes
    """
    # Find missing genes
    missing_genes = set(gene_list) - set(expression_df.columns)
    
    # Add zero columns for missing genes
    if missing_genes:
        zero_df = pd.DataFrame(
            0.0, 
            index=expression_df.index, 
            columns=list(missing_genes)
        )
        expression_df = pd.concat([expression_df, zero_df], axis=1)
    
    # Reorder columns to match gene list
    aligned_df = expression_df[gene_list]
    
    return aligned_df


class SCFoundationProcessor:
    """Simple processor for scFoundation data preparation."""
    
    def __init__(self):
        pass
    
    def main_gene_selection(
        self, 
        expression_df: pd.DataFrame, 
        gene_list: List[str]
    ) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
        """
        Align genes to scFoundation requirements.
        
        Args:
            expression_df: Expression DataFrame
            gene_list: Target gene list
            
        Returns:
            Aligned DataFrame, missing genes, and gene mask DataFrame
        """
        # Find missing genes
        missing_genes = list(set(gene_list) - set(expression_df.columns))
        
        # Add zero padding for missing genes
        if missing_genes:
            padding_df = pd.DataFrame(
                np.zeros((expression_df.shape[0], len(missing_genes))),
                columns=missing_genes,
                index=expression_df.index
            )
            
            # Concatenate dataframes
            combined_df = pd.concat([expression_df, padding_df], axis=1)
        else:
            combined_df = expression_df.copy()
        
        # Reorder to match gene list
        aligned_df = combined_df[gene_list]
        
        # Create gene mask
        var_df = pd.DataFrame(index=gene_list)
        var_df['mask'] = [1 if gene in missing_genes else 0 for gene in gene_list]
        
        return aligned_df, missing_genes, var_df
