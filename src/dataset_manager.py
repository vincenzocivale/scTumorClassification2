"""
Dataset Manager for scFoundation Embeddings

Handles data processing, embedding generation, and HuggingFace dataset creation.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Any, Union
import scanpy as sc
import anndata as ad
from anndata import AnnData
from scipy.sparse import issparse
import scipy.sparse
import warnings
from tqdm import tqdm

try:
    from datasets import Dataset
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False
    warnings.warn("HuggingFace datasets not available")

from .embedder import SCFoundationEmbedder


class EmbeddingDatasetManager:
    """Manage embedding generation and dataset creation."""
    
    def __init__(
        self,
        model_path: str,
        gene_list_path: str,
        output_dir: str,
        device: Optional[str] = None
    ):
        """
        Initialize the dataset manager.
        
        Args:
            model_path: Path to scFoundation model checkpoint
            gene_list_path: Path to gene list TSV file
            output_dir: Directory to save datasets
            device: Device to use for computation
        """
        self.model_path = model_path
        self.gene_list_path = gene_list_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize embedder
        self.embedder = SCFoundationEmbedder(model_path, device=device)
        self.embedder.load_model('cell')
        self.gene_list = self.embedder.load_gene_list(gene_list_path)
    
    def load_data(self, data_path: Union[str, AnnData]) -> Dict:
        """
        Load data without converting entire sparse matrix to dense.
        Returns data structure for lazy processing.
        """
        if isinstance(data_path, AnnData):
            adata = data_path
            print(f"[LOAD] Processing AnnData object with {adata.shape[0]} cells...")
        else:
            print(f"[LOAD] Loading data from {data_path}...")
            adata = ad.read_h5ad(data_path, backed='r')
        
        # Check if raw data exists
        if adata.raw is not None:
            print(f"[LOAD] Using raw data: {adata.raw.shape}")
            
            # Check for gene names in different columns with priority order
            if 'Gene' in adata.raw.var.columns:
                gene_names = adata.raw.var['Gene'].tolist()
                print(f"[LOAD] Using gene names from 'Gene' column")
            elif 'feature_name' in adata.raw.var.columns:
                gene_names = adata.raw.var['feature_name'].tolist()
                print(f"[LOAD] Using gene names from 'feature_name' column")
            else:
                gene_names = adata.raw.var_names.tolist()
                print(f"[LOAD] Using gene names from var_names")
            
            # Handle annotations properly
            if 'ann_finest_level' in adata.obs.columns:
                annotations = adata.obs['ann_finest_level'].tolist()
            else:
                annotations = ['Unknown'] * adata.shape[0]
            
            return {
                'adata': adata,
                'use_raw': True,
                'n_cells': adata.shape[0],
                'n_genes': adata.raw.shape[1],
                'gene_names': gene_names,
                'cell_ids': adata.obs.index.tolist(),
                'annotations': annotations
            }
        else:
            print(f"[LOAD] Using main data: {adata.shape}")
            
            # Check for gene names in different columns with priority order
            if 'Gene' in adata.var.columns:
                gene_names = adata.var['Gene'].tolist()
                print(f"[LOAD] Using gene names from 'Gene' column")
            elif 'feature_name' in adata.var.columns:
                gene_names = adata.var['feature_name'].tolist()
                print(f"[LOAD] Using gene names from 'feature_name' column")
            else:
                gene_names = adata.var_names.tolist()
                print(f"[LOAD] Using gene names from var_names")
            
            # Handle annotations properly
            if 'ann_finest_level' in adata.obs.columns:
                annotations = adata.obs['ann_finest_level'].tolist()
            else:
                annotations = ['Unknown'] * adata.shape[0]
            
            return {
                'adata': adata,
                'use_raw': False,
                'n_cells': adata.shape[0],
                'n_genes': adata.shape[1],
                'gene_names': gene_names,
                'cell_ids': adata.obs.index.tolist(),
                'annotations': annotations
            }
        
    def process_data(self, data_dict: Dict, input_type: str = 'singlecell', 
                pre_normalized: str = 'F', target_resolution: str = 't5',
                batch_size: int = 1000) -> Dict:
        """
        Process data in batches to avoid memory issues.
        """
        adata = data_dict['adata']
        use_raw = data_dict['use_raw']
        n_cells = data_dict['n_cells']
        gene_names = data_dict['gene_names']
        
        print(f"[PROCESS] Processing {n_cells} cells in batches of {batch_size}...")
        
        # Initialize global progress bar
        total_cells = n_cells
        pbar = tqdm(total=total_cells, desc="Generating embeddings", unit="cells")
        
        all_embeddings = []
        all_cell_ids = []
        all_annotations = []
        
        # Process in batches
        n_batches = (n_cells + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, n_cells)
            current_batch_size = end_idx - start_idx
            
            # Load only this batch into memory
            try:
                batch_data = adata[start_idx:end_idx].to_memory()
            except Exception as e:
                print(f"[ERROR] Failed to load batch {batch_idx}: {e}")
                # Skip this batch and continue
                pbar.update(current_batch_size)
                continue
            
            # Extract expression data for this batch only
            if use_raw and batch_data.raw is not None:
                X_batch = batch_data.raw.X
                # Check for gene names in different columns with priority order
                if 'Gene' in batch_data.raw.var.columns:
                    batch_gene_names = batch_data.raw.var['Gene'].tolist()
                elif 'feature_name' in batch_data.raw.var.columns:
                    batch_gene_names = batch_data.raw.var['feature_name'].tolist()
                else:
                    batch_gene_names = batch_data.raw.var_names.tolist()
            else:
                X_batch = batch_data.X
                # Check for gene names in different columns with priority order
                if 'Gene' in batch_data.var.columns:
                    batch_gene_names = batch_data.var['Gene'].tolist()
                elif 'feature_name' in batch_data.var.columns:
                    batch_gene_names = batch_data.var['feature_name'].tolist()
                else:
                    batch_gene_names = batch_data.var_names.tolist()
            
            # Convert only this batch to dense (much smaller memory footprint)
            if hasattr(X_batch, 'toarray'):
                X_batch = X_batch.toarray().astype(np.float32)
            else:
                X_batch = np.array(X_batch, dtype=np.float32)
            
            # Create DataFrame for gene alignment
            expression_df = pd.DataFrame(X_batch, columns=batch_gene_names)
            
            # Align genes and generate embeddings for this batch
            aligned_df = self.embedder.align_genes(expression_df)
            X_aligned = aligned_df.values
            
            # Preprocess and generate embeddings
            processed_data = self.embedder.preprocess_expression(
                X_aligned, 
                input_type=input_type,
                pre_normalized=pre_normalized,
                target_resolution=target_resolution
            )
            
            batch_embeddings = self.embedder.generate_embeddings(
                processed_data,
                pbar=None,  # Don't pass pbar to avoid double updates
                start_offset=len(all_cell_ids)
            )
            
            # Store results
            all_embeddings.append(batch_embeddings)
            all_cell_ids.extend(batch_data.obs.index.tolist())
            
            # Handle annotations properly
            if 'ann_finest_level' in batch_data.obs.columns:
                batch_annotations = batch_data.obs['ann_finest_level'].tolist()
            else:
                batch_annotations = ['Unknown'] * len(batch_data)
            all_annotations.extend(batch_annotations)
            
            # Update progress for this batch
            pbar.update(current_batch_size)
            
            # Clear memory
            del batch_data, X_batch, expression_df, aligned_df, processed_data, batch_embeddings
        
        pbar.close()
        
        # Concatenate all embeddings
        print(f"[PROCESS] Concatenating embeddings from {len(all_embeddings)} batches...")
        final_embeddings = np.concatenate(all_embeddings, axis=0)
        
        print(f"[PROCESS] Final embeddings shape: {final_embeddings.shape}")
        
        return {
            'embeddings': final_embeddings,
            'cell_ids': all_cell_ids,
            'annotations': all_annotations
        }
    
    def save_dataset(
        self,
        result_dict: Dict[str, Any],
        dataset_name: str,
        save_formats: List[str] = ['hf', 'numpy', 'csv']
    ) -> Dict[str, str]:
        """
        Save embeddings and metadata in various formats.
        
        Args:
            result_dict: Results from process_data()
            dataset_name: Name for the dataset
            save_formats: List of formats to save ('hf', 'numpy', 'csv', 'pkl')
            
        Returns:
            Dictionary of saved file paths
        """
        embeddings = result_dict['embeddings']
        cell_ids = result_dict['cell_ids']
        annotations = result_dict['annotations']
        
        saved_paths = {}
        dataset_dir = self.output_dir / dataset_name
        dataset_dir.mkdir(exist_ok=True)
        
        # Save embeddings as numpy array
        if 'numpy' in save_formats:
            emb_path = dataset_dir / 'embeddings.npy'
            np.save(emb_path, embeddings)
            saved_paths['embeddings'] = str(emb_path)
        
        # Save metadata as CSV
        if 'csv' in save_formats:
            metadata_dict = {'cell_id': cell_ids}
            if annotations is not None:
                metadata_dict['annotation'] = annotations
            
            metadata_df = pd.DataFrame(metadata_dict)
            csv_path = dataset_dir / 'metadata.csv'
            metadata_df.to_csv(csv_path, index=False)
            saved_paths['metadata_csv'] = str(csv_path)
        
        # Save as HuggingFace dataset
        if 'hf' in save_formats and HF_DATASETS_AVAILABLE:
            hf_dict = {
                'cell_id': cell_ids,
                'embeddings': embeddings.tolist()
            }
            if annotations is not None:
                hf_dict['annotation'] = annotations
            
            dataset = Dataset.from_dict(hf_dict)
            hf_path = dataset_dir / 'hf_dataset'
            dataset.save_to_disk(str(hf_path))
            saved_paths['hf_dataset'] = str(hf_path)
        
        # Save pickle for easy loading
        if 'pkl' in save_formats:
            import pickle
            pkl_dict = {
                'embeddings': embeddings,
                'cell_ids': cell_ids,
                'annotations': annotations,
                'embedding_dim': result_dict['embedding_dim'],
                'n_cells': result_dict['n_cells']
            }
            pkl_path = dataset_dir / 'dataset.pkl'
            with open(pkl_path, 'wb') as f:
                pickle.dump(pkl_dict, f)
            saved_paths['pickle'] = str(pkl_path)
        
        return saved_paths
    
    def process_and_save(
        self,
        data_path: str,
        dataset_name: str,
        cell_id_column: Optional[str] = None,
        annotation_column: Optional[str] = None,
        input_type: str = 'singlecell',
        pre_normalized: str = 'F',
        target_resolution: str = 't5',
        batch_size: int = 1000,
        save_formats: List[str] = ['hf', 'numpy', 'csv']
    ) -> Dict[str, str]:
        """
        Complete pipeline: load data, generate embeddings, and save dataset.
        
        Args:
            data_path: Path to input data
            dataset_name: Name for output dataset
            cell_id_column: Column name for cell IDs (CSV only)
            annotation_column: Column name for annotations
            input_type: 'singlecell' or 'bulk'
            pre_normalized: Normalization status
            target_resolution: Resolution string
            batch_size: Processing batch size
            save_formats: Output formats
            
        Returns:
            Dictionary of saved file paths
        """
        # Load data
        data_dict = self.load_data(data_path)
        
        # Update annotations if specified
        if annotation_column and annotation_column != 'ann_finest_level':
            adata = data_dict['adata']
            if annotation_column in adata.obs.columns:
                data_dict['annotations'] = adata.obs[annotation_column].tolist()
                print(f"[LOAD] Updated annotations to use column: {annotation_column}")
        
        # Process and generate embeddings
        result_dict = self.process_data(
            data_dict,
            input_type=input_type,
            pre_normalized=pre_normalized,
            target_resolution=target_resolution,
            batch_size=batch_size
        )
        
        # Save dataset
        saved_paths = self.save_dataset(
            result_dict,
            dataset_name,
            save_formats=save_formats
        )
        
        return saved_paths
