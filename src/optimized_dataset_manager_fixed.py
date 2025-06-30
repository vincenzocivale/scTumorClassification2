"""
Optimized Dataset Manager for scFoundation Embeddings

Key optimizations:
1. Pre-computed gene mapping
2. Vectorized preprocessing
3. True batch processing
4. Memory-efficient data loading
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
import torch

try:
    from datasets import Dataset
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False
    warnings.warn("HuggingFace datasets not available")

from .optimized_embedder import OptimizedSCFoundationEmbedder


class OptimizedEmbeddingDatasetManager:
    """Optimized dataset manager with improved performance."""
    
    def __init__(
        self,
        model_path: str,
        gene_list_path: str,
        output_dir: str,
        device: Optional[str] = None,
        inference_batch_size: int = 128
    ):
        """
        Initialize the optimized dataset manager.
        
        Args:
            model_path: Path to scFoundation model checkpoint
            gene_list_path: Path to gene list TSV file
            output_dir: Directory to save datasets
            device: Device to use for computation
            inference_batch_size: Batch size for model inference
        """
        self.model_path = model_path
        self.gene_list_path = gene_list_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.inference_batch_size = inference_batch_size
        
        # Initialize embedder
        self.embedder = OptimizedSCFoundationEmbedder(model_path, device=device)
        self.embedder.load_model('cell')
        self.gene_list = self.embedder.load_gene_list(gene_list_path)
        
        # Gene mapping will be prepared once we see the data
        self.gene_mapping_prepared = False
    
    def load_data_info(self, data_path: Union[str, AnnData]) -> Dict:
        """
        Load basic data information without loading full dataset into memory.
        """
        if isinstance(data_path, AnnData):
            adata = data_path
            print(f"[LOAD] Processing AnnData object with {adata.shape[0]} cells...")
        else:
            print(f"[LOAD] Loading data from {data_path}...")
            adata = ad.read_h5ad(data_path, backed='r')
        
        # Determine which data to use and get gene names
        if adata.raw is not None:
            print(f"[LOAD] Using raw data: {adata.raw.shape}")
            
            if 'Gene' in adata.raw.var.columns:
                gene_names = adata.raw.var['Gene'].tolist()
                print(f"[LOAD] Using gene names from 'Gene' column")
            elif 'feature_name' in adata.raw.var.columns:
                gene_names = adata.raw.var['feature_name'].tolist()
                print(f"[LOAD] Using gene names from 'feature_name' column")
            else:
                gene_names = adata.raw.var_names.tolist()
                print(f"[LOAD] Using gene names from var_names")
            
            n_genes = adata.raw.shape[1]
            use_raw = True
        else:
            print(f"[LOAD] Using main data: {adata.shape}")
            
            if 'Gene' in adata.var.columns:
                gene_names = adata.var['Gene'].tolist()
                print(f"[LOAD] Using gene names from 'Gene' column")
            elif 'feature_name' in adata.var.columns:
                gene_names = adata.var['feature_name'].tolist()
                print(f"[LOAD] Using gene names from 'feature_name' column")
            else:
                gene_names = adata.var_names.tolist()
                print(f"[LOAD] Using gene names from var_names")
            
            n_genes = adata.shape[1]
            use_raw = False
        
        # Get annotations
        if 'ann_finest_level' in adata.obs.columns:
            annotations = adata.obs['ann_finest_level'].tolist()
        else:
            annotations = ['Unknown'] * adata.shape[0]
        
        # Prepare gene mapping once
        if not self.gene_mapping_prepared:
            self.embedder.prepare_gene_mapping(gene_names)
            self.gene_mapping_prepared = True
        
        return {
            'adata': adata,
            'use_raw': use_raw,
            'n_cells': adata.shape[0],
            'n_genes': n_genes,
            'gene_names': gene_names,
            'cell_ids': adata.obs.index.tolist(),
            'annotations': annotations
        }
    
    def process_data_optimized(
        self, 
        data_dict: Dict, 
        input_type: str = 'singlecell',
        pre_normalized: str = 'F', 
        target_resolution: str = 't5',
        data_batch_size: int = 10000
    ) -> Dict:
        """
        Optimized data processing with vectorized operations.
        """
        adata = data_dict['adata']
        use_raw = data_dict['use_raw']
        n_cells = data_dict['n_cells']
        
        print(f"[PROCESS] Processing {n_cells} cells with optimized pipeline...")
        print(f"  Data batch size: {data_batch_size}")
        print(f"  Inference batch size: {self.inference_batch_size}")
        
        all_embeddings = []
        all_cell_ids = []
        all_annotations = []
        
        # Process in data batches
        n_batches = (n_cells + data_batch_size - 1) // data_batch_size
        
        for batch_idx in tqdm(range(n_batches), desc="Processing data batches"):
            start_idx = batch_idx * data_batch_size
            end_idx = min((batch_idx + 1) * data_batch_size, n_cells)
            
            print(f"\n[BATCH {batch_idx + 1}/{n_batches}] Processing cells {start_idx}-{end_idx-1}...")
            
            # Load batch into memory
            try:
                if isinstance(adata, AnnData) and not hasattr(adata, 'filename'):
                    # In-memory AnnData
                    batch_data = adata[start_idx:end_idx]
                else:
                    # Backed AnnData
                    batch_data = adata[start_idx:end_idx].to_memory()
            except Exception as e:
                print(f"[ERROR] Failed to load batch {batch_idx}: {e}")
                continue
            
            # Extract expression data
            if use_raw and batch_data.raw is not None:
                X_batch = batch_data.raw.X
            else:
                X_batch = batch_data.X
            
            # Convert to dense if needed
            if hasattr(X_batch, 'toarray'):
                X_batch = X_batch.toarray().astype(np.float32)
            else:
                X_batch = np.array(X_batch, dtype=np.float32)
            
            print(f"  Loaded batch data: {X_batch.shape}")
            
            # Vectorized gene alignment
            print(f"  Aligning genes...")
            X_aligned = self.embedder.align_genes_vectorized(X_batch)
            print(f"  Aligned shape: {X_aligned.shape}")
            
            # Vectorized preprocessing
            print(f"  Preprocessing...")
            processed_data = self.embedder.preprocess_expression_vectorized(
                X_aligned,
                input_type=input_type,
                pre_normalized=pre_normalized,
                target_resolution=target_resolution
            )
            print(f"  Processed shape: {processed_data.shape}")
            
            # Generate embeddings with batched inference
            print(f"  Generating embeddings...")
            batch_embeddings = self.embedder.generate_embeddings_batched(
                processed_data,
                inference_batch_size=self.inference_batch_size
            )
            print(f"  Generated embeddings: {batch_embeddings.shape}")
            
            # Store results
            all_embeddings.append(batch_embeddings)
            all_cell_ids.extend(batch_data.obs.index.tolist())
            
            # Handle annotations
            if 'ann_finest_level' in batch_data.obs.columns:
                batch_annotations = batch_data.obs['ann_finest_level'].tolist()
            else:
                batch_annotations = ['Unknown'] * len(batch_data)
            all_annotations.extend(batch_annotations)
            
            # Memory cleanup
            del batch_data, X_batch, X_aligned, processed_data, batch_embeddings
            
            # Periodic CUDA cache cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Concatenate all embeddings
        print(f"\n[PROCESS] Concatenating embeddings from {len(all_embeddings)} batches...")
        final_embeddings = np.concatenate(all_embeddings, axis=0)
        
        print(f"[PROCESS] Final embeddings shape: {final_embeddings.shape}")
        
        return {
            'embeddings': final_embeddings,
            'cell_ids': all_cell_ids,
            'annotations': all_annotations,
            'embedding_dim': final_embeddings.shape[1],
            'n_cells': final_embeddings.shape[0]
        }
    
    def save_dataset(self, result_dict: Dict[str, Any], dataset_name: str, save_formats: List[str] = ['hf']) -> Dict[str, str]:
        """Save the generated dataset in specified formats."""
        
        embeddings = result_dict['embeddings']
        cell_ids = result_dict['cell_ids']
        annotations = result_dict['annotations']
        
        dataset_dir = self.output_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = {}
        
        print(f"[SAVE] Saving dataset to {dataset_dir}...")
        
        # Save as HuggingFace Dataset
        if 'hf' in save_formats and HF_DATASETS_AVAILABLE:
            print(f"[SAVE] Creating HuggingFace dataset...")
            
            # Create dataset dictionary
            dataset_dict = {
                'cell_id': cell_ids,
                'embeddings': embeddings.tolist(),
                'annotations': annotations
            }
            
            # Create HF dataset
            dataset = Dataset.from_dict(dataset_dict)
            
            # Save to disk
            hf_path = dataset_dir / 'hf_dataset'
            dataset.save_to_disk(str(hf_path))
            saved_paths['hf_dataset'] = str(hf_path)
            print(f"[SAVE] HuggingFace dataset saved to {hf_path}")
        
        # Save as NumPy arrays
        if 'numpy' in save_formats:
            np.save(dataset_dir / 'embeddings.npy', embeddings)
            np.save(dataset_dir / 'cell_ids.npy', np.array(cell_ids))
            np.save(dataset_dir / 'annotations.npy', np.array(annotations))
            saved_paths['numpy'] = str(dataset_dir)
            print(f"[SAVE] NumPy arrays saved to {dataset_dir}")
        
        # Save as pickle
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
            print(f"[SAVE] Pickle file saved to {pkl_path}")
        
        return saved_paths
    
    def process_and_save_optimized(
        self,
        data_path: Union[str, AnnData],
        dataset_name: str,
        annotation_column: Optional[str] = None,
        input_type: str = 'singlecell',
        pre_normalized: str = 'F',
        target_resolution: str = 't5',
        data_batch_size: int = 10000,
        save_formats: List[str] = ['hf']
    ) -> Dict[str, str]:
        """
        Optimized complete pipeline.
        """
        # Load data info
        data_dict = self.load_data_info(data_path)
        
        # Update annotations if specified
        if annotation_column and annotation_column != 'ann_finest_level':
            adata = data_dict['adata']
            if annotation_column in adata.obs.columns:
                data_dict['annotations'] = adata.obs[annotation_column].tolist()
                print(f"[LOAD] Updated annotations to use column: {annotation_column}")
        
        # Process with optimizations
        result_dict = self.process_data_optimized(
            data_dict,
            input_type=input_type,
            pre_normalized=pre_normalized,
            target_resolution=target_resolution,
            data_batch_size=data_batch_size
        )
        
        # Save dataset
        saved_paths = self.save_dataset(
            result_dict,
            dataset_name,
            save_formats=save_formats
        )
        
        return saved_paths
