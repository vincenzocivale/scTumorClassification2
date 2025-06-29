"""
Module for Single Cell Data Preprocessing and Inference

This module provides a clean interface for:
1. Preprocessing single-cell RNA-seq data to match scFoundation requirements
2. Performing inference with the scFoundation model to generate embeddings



Usage:
    from sc_foundation import SCFoundationProcessor, SCFoundationInference
    
    # Preprocessing
    processor = SCFoundationProcessor()
    processed_data = processor.preprocess_data(data_path, save_path)
    
    # Inference
    inferencer = SCFoundationInference(model_path)
    embeddings = inferencer.get_embeddings(data, output_type='cell')
"""

import scanpy as sc
import pandas as pd
import numpy as np
import torch
from scipy import sparse
from scipy.sparse import issparse, csc_matrix
from tqdm import tqdm
import os
import math
import random
from typing import Optional, Union, Tuple, List
import warnings

class SCFoundationProcessor:
    """
    Class for preprocessing single-cell RNA-seq data for scFoundation model.
    
    This class handles:
    - Gene symbol alignment to scFoundation's 19,264 gene list
    - Quality control filtering
    - Data format conversion
    - Saving processed data
    """
    
    def __init__(self, gene_list_path: Optional[str] = None):
        """
        Initialize the processor.
        
        Args:
            gene_list_path: Path to the gene list file. If None, uses the default 19,264 genes.
        """
        self.gene_list = self._load_gene_list(gene_list_path)
        sc.settings.set_figure_params(dpi=80, facecolor='white')
    
    def _load_gene_list(self, gene_list_path: Optional[str]) -> List[str]:
        """Load the standard gene list for scFoundation."""
        if gene_list_path and os.path.exists(gene_list_path):
            gene_list_df = pd.read_csv(gene_list_path, header=0, delimiter='\t')
            return list(gene_list_df['gene_name'])
        else:
            # Default 19,264 genes - you should provide the actual gene list file
            warnings.warn("Gene list file not found. Please provide the OS_scRNA_gene_index.19264.tsv file.")
            return []
    
    def main_gene_selection(self, X_df: pd.DataFrame, gene_list: List[str]) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
        """
        Align gene symbols to the standard list and pad missing genes with zeros.
        
        Args:
            X_df: DataFrame with cells as rows and genes as columns
            gene_list: List of target genes
            
        Returns:
            Tuple of (aligned_dataframe, missing_genes, metadata)
        """
        to_fill_columns = list(set(gene_list) - set(X_df.columns))
        padding_df = pd.DataFrame(
            np.zeros((X_df.shape[0], len(to_fill_columns))), 
            columns=to_fill_columns, 
            index=X_df.index
        )
        
        X_df = pd.DataFrame(
            np.concatenate([df.values for df in [X_df, padding_df]], axis=1), 
            index=X_df.index, 
            columns=list(X_df.columns) + list(padding_df.columns)
        )
        X_df = X_df[gene_list]
        
        var = pd.DataFrame(index=X_df.columns)
        var['mask'] = [1 if i in to_fill_columns else 0 for i in list(var.index)]
        
        return X_df, to_fill_columns, var
    
    def basic_filter(self, adata: sc.AnnData, qc_min_genes: int = 200, 
                    qc_min_cells: int = 0, plot_show: bool = False) -> sc.AnnData:
        """
        Perform basic quality control filtering.
        
        Args:
            adata: AnnData object
            qc_min_genes: Minimum genes per cell threshold
            qc_min_cells: Minimum cells per gene threshold
            plot_show: Whether to show plots
            
        Returns:
            Filtered AnnData object
        """
        if plot_show:
            sc.pl.highest_expr_genes(adata, n_top=20, save='_20TopGene.png', show=plot_show)
        
        print(f'Before filter: {adata.shape[0]} Cells, {adata.shape[1]} Genes')
        sc.pp.filter_cells(adata, min_genes=qc_min_genes)
        sc.pp.filter_genes(adata, min_cells=qc_min_cells)
        print(f'After filter: {adata.shape[0]} Cells, {adata.shape[1]} Genes')
        
        return adata
    
    def qc_metrics_info(self, adata: sc.AnnData, plot_show: bool = False) -> sc.AnnData:
        """
        Calculate and visualize quality control metrics.
        
        Args:
            adata: AnnData object
            plot_show: Whether to show plots
            
        Returns:
            AnnData object with QC metrics added
        """
        # Annotate mitochondrial genes
        adata.var['mt'] = adata.var_names.str.startswith('MT-')
        sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
        
        if plot_show:
            sc.pl.violin(adata, ['n_genes_by_counts', 'total_counts', 'pct_counts_mt'],
                        jitter=0.4, multi_panel=True, save='_QC_guide.png', show=plot_show)
            sc.pl.scatter(adata, x='total_counts', y='pct_counts_mt', 
                         save='_pct_counts_mt.png', show=plot_show)
            sc.pl.scatter(adata, x='total_counts', y='n_genes_by_counts',
                         save='_n_genes_by_counts.png', show=plot_show)
        
        return adata
    
    def save_adata_h5ad(self, adata: sc.AnnData, out_path: str, shrink_to_sparse: bool = False):
        """
        Save AnnData object in H5AD format.
        
        Args:
            adata: AnnData object to save
            out_path: Output file path
            shrink_to_sparse: Whether to convert to sparse format
        """
        if shrink_to_sparse:
            if adata.raw is None:
                adata.X = sparse.csr_matrix(adata.X)
            else:
                adata.X = sparse.csr_matrix(adata.X)
                adata_raw_tmp = adata.raw.to_adata()
                adata_raw_tmp.X = sparse.csr_matrix(adata_raw_tmp.X)
                adata.raw = adata_raw_tmp
        
        adata.write_h5ad(out_path)
        print('Data saved successfully')
    
    def read_adata_h5ad(self, h5ad_path: str, expand_from_sparse: bool = False) -> sc.AnnData:
        """
        Read AnnData object from H5AD format.
        
        Args:
            h5ad_path: Path to H5AD file
            expand_from_sparse: Whether to convert from sparse to dense format
            
        Returns:
            AnnData object
        """
        if expand_from_sparse:
            adata = sc.read_h5ad(h5ad_path)
            if adata.raw is None:
                adata.X = sparse.csr_matrix.toarray(adata.X)
            else:
                adata.X = sparse.csr_matrix.toarray(adata.X)
                adata_raw_tmp = adata.raw.to_adata()
                adata_raw_tmp.X = sparse.csr_matrix.toarray(adata_raw_tmp.X)
                adata.raw = adata_raw_tmp
        else:
            adata = sc.read_h5ad(h5ad_path)
        
        return adata
    
    def preprocess_data(self, data_path: str, save_path: str, 
                       qc_min_genes: int = 200, qc_min_cells: int = 0,
                       plot_show: bool = False) -> sc.AnnData:
        """
        Complete preprocessing pipeline for single-cell data.
        
        Args:
            data_path: Path to input data (supports 10x, CSV, H5AD formats)
            save_path: Path to save processed data
            qc_min_genes: Minimum genes per cell threshold
            qc_min_cells: Minimum cells per gene threshold
            plot_show: Whether to show QC plots
            
        Returns:
            Processed AnnData object
        """
        # Set figure directory
        sc.settings.figdir = os.path.join(os.path.dirname(save_path), 'figures/')
        os.makedirs(sc.settings.figdir, exist_ok=True)
        
        # Load data based on file type
        if os.path.isdir(data_path):
            # 10x format
            adata = sc.read_10x_mtx(data_path)
        elif data_path.endswith('.h5ad'):
            adata = sc.read_h5ad(data_path)
        elif data_path.endswith('.csv') or data_path.endswith('.csv.gz'):
            data_df = pd.read_csv(data_path, index_col=0)
            adata = sc.AnnData(data_df.T)  # Transpose if genes are columns
        else:
            raise ValueError("Unsupported file format. Use 10x directory, H5AD, or CSV files.")
        
        # Convert sparse matrix to DataFrame for gene selection
        if issparse(adata.X):
            X_df = pd.DataFrame(
                sparse.csr_matrix.toarray(adata.X),
                index=adata.obs.index.tolist(),
                columns=adata.var.index.tolist()
            )
        else:
            X_df = pd.DataFrame(
                adata.X,
                index=adata.obs.index.tolist(),
                columns=adata.var.index.tolist()
            )
        
        # Align genes to scFoundation standard
        if len(self.gene_list) > 0:
            print("Aligning genes to scFoundation standard...")
            X_df, to_fill_columns, var = self.main_gene_selection(X_df, self.gene_list)
            
            # Create new AnnData with aligned genes
            adata_aligned = sc.AnnData(X_df)
            adata_aligned.obs = adata.obs.copy()
            if hasattr(adata, 'uns'):
                adata_aligned.uns = adata.uns.copy()
        else:
            adata_aligned = adata
        
        # Apply quality control
        adata_filtered = self.basic_filter(adata_aligned, qc_min_genes, qc_min_cells, plot_show)
        adata_final = self.qc_metrics_info(adata_filtered, plot_show)
        
        # Save processed data
        self.save_adata_h5ad(adata_final, save_path)
        
        return adata_final

