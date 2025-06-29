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
    
    def load_data(
        self,
        data_path: Union[str, Path, sc.AnnData],
        cell_id_column: Optional[str] = None,
        annotation_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Load and prepare data for embedding generation.
        
        Args:
            data_path: Path to input data (h5ad, csv, npz, npy) or AnnData object
            cell_id_column: Column name for cell IDs (for CSV)
            annotation_column: Column name for cell annotations
            
        Returns:
            Dictionary containing expression data and metadata
        """
        # Handle AnnData object directly
        if isinstance(data_path, sc.AnnData):
            adata = data_path
            
            # Extract expression data
            if adata.raw is not None:
                X = adata.raw.X
                if hasattr(adata.raw, 'var') and 'feature_name' in adata.raw.var.columns:
                    gene_names = adata.raw.var['feature_name'].tolist()
                else:
                    gene_names = adata.raw.var_names.tolist()
            else:
                X = adata.X
                gene_names = adata.var_names.tolist()
            
            # Convert to dense/array format handling backed mode
            print(f"[LOAD] X type: {type(X)}")
            if hasattr(X, 'toarray'):  # Sparse matrix or backed dataset
                print(f"[LOAD] Converting sparse/backed matrix to dense...")
                X = X.toarray()
            elif not isinstance(X, np.ndarray):
                # For other backed datasets, convert to array
                print(f"[LOAD] Converting backed dataset to array...")
                X = np.array(X)
            
            # Ensure float32 type
            X = X.astype(np.float32)
            
            # Create expression DataFrame
            expression_df = pd.DataFrame(X, index=adata.obs_names, columns=gene_names)
            
            # Extract metadata
            cell_ids = adata.obs_names.tolist()
            annotations = None
            if annotation_column and annotation_column in adata.obs.columns:
                annotations = adata.obs[annotation_column].tolist()
                
        else:
            # Handle file path
            data_path = Path(data_path)
            
            if data_path.suffix == '.h5ad':
                # Load AnnData
                adata = sc.read_h5ad(data_path)
                
                # Extract expression data
                if adata.raw is not None:
                    X = adata.raw.X
                    if hasattr(adata.raw, 'var') and 'feature_name' in adata.raw.var.columns:
                        gene_names = adata.raw.var['feature_name'].tolist()
                    else:
                        gene_names = adata.raw.var_names.tolist()
                else:
                    X = adata.X
                    gene_names = adata.var_names.tolist()
                
                # Convert to dense/array format handling backed mode
                print(f"[LOAD] X type: {type(X)}")
                if hasattr(X, 'toarray'):  # Sparse matrix or backed dataset
                    print(f"[LOAD] Converting sparse/backed matrix to dense...")
                    X = X.toarray()
                elif not isinstance(X, np.ndarray):
                    # For other backed datasets, convert to array
                    print(f"[LOAD] Converting backed dataset to array...")
                    X = np.array(X)
                
                # Ensure float32 type
                X = X.astype(np.float32)
                
                # Create expression DataFrame
                expression_df = pd.DataFrame(X, index=adata.obs_names, columns=gene_names)
                
                # Extract metadata
                cell_ids = adata.obs_names.tolist()
                annotations = None
                if annotation_column and annotation_column in adata.obs.columns:
                    annotations = adata.obs[annotation_column].tolist()
                    
            elif data_path.suffix == '.csv':
                # Load CSV
                expression_df = pd.read_csv(data_path, index_col=cell_id_column or 0)
                cell_ids = expression_df.index.tolist()
                
                # Extract annotations if specified
                annotations = None
                if annotation_column and annotation_column in expression_df.columns:
                    annotations = expression_df[annotation_column].tolist()
                    expression_df = expression_df.drop(columns=[annotation_column])
                    
            elif data_path.suffix == '.npz':
                # Load sparse matrix
                sparse_data = scipy.sparse.load_npz(data_path)
                expression_df = pd.DataFrame(sparse_data.toarray())
                cell_ids = [f"cell_{i}" for i in range(expression_df.shape[0])]
                annotations = None
                
            elif data_path.suffix == '.npy':
                # Load numpy array
                data_array = np.load(data_path)
                expression_df = pd.DataFrame(data_array)
                cell_ids = [f"cell_{i}" for i in range(expression_df.shape[0])]
                annotations = None
                
            else:
                raise ValueError(f"Unsupported file format: {data_path.suffix}")
        
        return {
            'expression_df': expression_df,
            'cell_ids': cell_ids,
            'annotations': annotations,
            'n_cells': len(cell_ids),
            'n_genes': expression_df.shape[1]
        }
    
    def process_data(
        self,
        data_dict: Dict[str, Any],
        input_type: str = 'singlecell',
        pre_normalized: str = 'F',
        target_resolution: str = 't5',
        batch_size: int = 1000
    ) -> Dict[str, Any]:
        """
        Process data and generate embeddings.
        
        Args:
            data_dict: Data dictionary from load_data()
            input_type: 'singlecell' or 'bulk'
            pre_normalized: Normalization status ('F', 'T', 'A')
            target_resolution: Target resolution string
            batch_size: Batch size for processing
            
        Returns:
            Dictionary containing embeddings and metadata
        """
        expression_df = data_dict['expression_df']
        cell_ids = data_dict['cell_ids']
        annotations = data_dict['annotations']
        
        # Align genes to scFoundation gene list
        aligned_df = self.embedder.align_genes(expression_df)
        
        # Preprocess for scFoundation
        processed_data = self.embedder.preprocess_expression(
            aligned_df.values,
            input_type=input_type,
            pre_normalized=pre_normalized,
            target_resolution=target_resolution
        )
        
        # Generate embeddings in batches with global progress bar
        all_embeddings = []
        n_batches = (len(cell_ids) + batch_size - 1) // batch_size
        
        print(f"Processing {len(cell_ids)} cells...")
        
        # Create global progress bar
        with tqdm(total=len(cell_ids), desc="Generating embeddings", unit="cells") as pbar:
            # Store reference to progress bar in embedder
            self.embedder._global_pbar = pbar
            
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min(start_idx + batch_size, len(cell_ids))
                
                batch_data = processed_data[start_idx:end_idx]
                batch_embeddings = self.embedder.generate_cell_embeddings(
                    batch_data, 
                    pool_type='all',
                    global_progress=True,
                    total_cells=len(cell_ids),
                    start_cell=start_idx
                )
                all_embeddings.append(batch_embeddings)
            
            # Clean up progress bar reference
            if hasattr(self.embedder, '_global_pbar'):
                delattr(self.embedder, '_global_pbar')
        
        embeddings = np.vstack(all_embeddings)
        
        return {
            'embeddings': embeddings,
            'cell_ids': cell_ids,
            'annotations': annotations,
            'embedding_dim': embeddings.shape[1],
            'n_cells': len(cell_ids)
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
        data_dict = self.load_data(
            data_path, 
            cell_id_column=cell_id_column,
            annotation_column=annotation_column
        )
        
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
