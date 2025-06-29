"""
Dataset utilities for scFoundation inference.

This module provides utilities for:
- Creating embedding datasets from multiple sources
- Managing and organizing embedding files
- Validating data compatibility
- Batch processing workflows
"""

import os
import json
import numpy as np
import pandas as pd
import scanpy as sc
from typing import List, Dict, Optional, Union, Tuple
from pathlib import Path
import logging
from tqdm import tqdm
import shutil
from datetime import datetime

from scfoundation_inference import SCFoundationInference
from inference_config import DEFAULT_PARAMS, SCFOUNDATION_CONSTANTS

logger = logging.getLogger(__name__)

class EmbeddingDataset:
    """
    Class for managing collections of embeddings from multiple sources.
    """
    
    def __init__(self, dataset_dir: str, name: str = "embedding_dataset"):
        """
        Initialize embedding dataset.
        
        Args:
            dataset_dir: Directory to store the dataset
            name: Name of the dataset
        """
        self.dataset_dir = Path(dataset_dir)
        self.name = name
        self.metadata_file = self.dataset_dir / "dataset_metadata.json"
        
        # Create dataset directory
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize or load metadata
        self.metadata = self._load_or_create_metadata()
    
    def _load_or_create_metadata(self) -> Dict:
        """Load existing metadata or create new."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        else:
            return {
                'dataset_name': self.name,
                'created_date': datetime.now().isoformat(),
                'last_updated': datetime.now().isoformat(),
                'samples': {},
                'embedding_type': None,
                'parameters': {},
                'statistics': {}
            }
    
    def _save_metadata(self):
        """Save metadata to file."""
        self.metadata['last_updated'] = datetime.now().isoformat()
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def add_sample(self, sample_id: str, embedding_path: str, 
                   source_data_path: str, labels: Optional[Dict] = None):
        """
        Add a sample to the dataset.
        
        Args:
            sample_id: Unique identifier for the sample
            embedding_path: Path to the embedding file
            source_data_path: Path to the original data
            labels: Optional labels/metadata for the sample
        """
        # Validate embedding file
        if not Path(embedding_path).exists():
            raise FileNotFoundError(f"Embedding file not found: {embedding_path}")
        
        # Load embedding to get shape and basic info
        embeddings = np.load(embedding_path)
        
        sample_info = {
            'embedding_path': str(embedding_path),
            'source_data_path': str(source_data_path),
            'shape': list(embeddings.shape),
            'dtype': str(embeddings.dtype),
            'size_mb': embeddings.nbytes / (1024 * 1024),
            'labels': labels or {},
            'added_date': datetime.now().isoformat()
        }
        
        self.metadata['samples'][sample_id] = sample_info
        self._update_statistics()
        self._save_metadata()
        
        logger.info(f"Added sample '{sample_id}' to dataset")
    
    def _update_statistics(self):
        """Update dataset statistics."""
        if not self.metadata['samples']:
            return
        
        shapes = [sample['shape'] for sample in self.metadata['samples'].values()]
        sizes = [sample['size_mb'] for sample in self.metadata['samples'].values()]
        
        self.metadata['statistics'] = {
            'n_samples': len(self.metadata['samples']),
            'total_size_mb': sum(sizes),
            'avg_size_mb': np.mean(sizes),
            'embedding_shapes': shapes,
            'consistent_shape': len(set([tuple(s) for s in shapes])) == 1
        }
    
    def get_sample(self, sample_id: str) -> Tuple[np.ndarray, Dict]:
        """
        Get embeddings and metadata for a sample.
        
        Args:
            sample_id: Sample identifier
            
        Returns:
            Tuple of (embeddings, metadata)
        """
        if sample_id not in self.metadata['samples']:
            raise KeyError(f"Sample '{sample_id}' not found in dataset")
        
        sample_info = self.metadata['samples'][sample_id]
        embeddings = np.load(sample_info['embedding_path'])
        
        return embeddings, sample_info
    
    def list_samples(self) -> List[str]:
        """Get list of all sample IDs."""
        return list(self.metadata['samples'].keys())
    
    def get_summary(self) -> Dict:
        """Get dataset summary."""
        return {
            'name': self.metadata['dataset_name'],
            'n_samples': self.metadata['statistics'].get('n_samples', 0),
            'total_size_mb': self.metadata['statistics'].get('total_size_mb', 0),
            'embedding_type': self.metadata.get('embedding_type'),
            'created': self.metadata['created_date'],
            'last_updated': self.metadata['last_updated']
        }
    
    def export_embeddings_matrix(self, output_path: str, sample_ids: Optional[List[str]] = None):
        """
        Export embeddings as a single matrix.
        
        Args:
            output_path: Path to save the combined matrix
            sample_ids: Optional list of specific samples to include
        """
        if sample_ids is None:
            sample_ids = self.list_samples()
        
        embeddings_list = []
        sample_labels = []
        
        for sample_id in sample_ids:
            embeddings, _ = self.get_sample(sample_id)
            
            # For cell embeddings, add directly
            if len(embeddings.shape) == 2:
                embeddings_list.append(embeddings)
                sample_labels.extend([sample_id] * embeddings.shape[0])
            else:
                logger.warning(f"Skipping sample {sample_id} with shape {embeddings.shape}")
        
        if embeddings_list:
            combined_embeddings = np.vstack(embeddings_list)
            
            # Save as numpy array
            if output_path.endswith('.npy'):
                np.save(output_path, combined_embeddings)
            elif output_path.endswith('.csv'):
                df = pd.DataFrame(combined_embeddings)
                df['sample_id'] = sample_labels
                df.to_csv(output_path, index=False)
            else:
                raise ValueError("Output format must be .npy or .csv")
            
            logger.info(f"Exported combined embeddings: {combined_embeddings.shape} -> {output_path}")
        else:
            logger.warning("No valid embeddings found for export")

def create_tumor_embedding_dataset(data_sources: List[Dict], 
                                 output_dir: str,
                                 model_path: str,
                                 dataset_name: str = "tumor_embeddings",
                                 **inference_params) -> EmbeddingDataset:
    """
    Create an embedding dataset specifically for tumor classification.
    
    Args:
        data_sources: List of dictionaries with 'path', 'label', and optional 'metadata'
        output_dir: Directory to create the dataset
        model_path: Path to scFoundation model
        dataset_name: Name for the dataset
        **inference_params: Parameters for inference
        
    Returns:
        EmbeddingDataset object
    """
    logger.info(f"Creating tumor embedding dataset: {dataset_name}")
    logger.info(f"Processing {len(data_sources)} data sources")
    
    # Initialize dataset
    dataset = EmbeddingDataset(output_dir, dataset_name)
    
    # Initialize inference engine
    inferencer = SCFoundationInference(model_path)
    inferencer.load_gene_list()
    
    # Set up inference parameters
    params = DEFAULT_PARAMS.copy()
    params.update(inference_params)
    
    # Load model
    model_type = 'gene' if params['output_type'].startswith('gene') else 'cell'
    inferencer.load_model(model_type)
    
    # Update dataset metadata
    dataset.metadata['embedding_type'] = params['output_type']
    dataset.metadata['parameters'] = params
    dataset._save_metadata()
    
    # Process each data source
    successful = 0
    failed = 0
    
    for i, source in enumerate(tqdm(data_sources, desc="Processing data sources")):
        source_path = source['path']
        source_label = source['label']
        source_metadata = source.get('metadata', {})
        
        # Generate sample ID
        sample_id = f"{source_label}_{Path(source_path).stem}"
        
        try:
            # Generate embedding path
            embedding_filename = f"{sample_id}_{params['output_type']}_embeddings.npy"
            embedding_path = dataset.dataset_dir / "embeddings" / embedding_filename
            embedding_path.parent.mkdir(exist_ok=True)
            
            # Generate embeddings
            inferencer.process_dataset(
                data_path=source_path,
                output_path=str(embedding_path),
                **params
            )
            
            # Add to dataset
            labels = {'tumor_type': source_label, **source_metadata}
            dataset.add_sample(sample_id, str(embedding_path), source_path, labels)
            
            successful += 1
            logger.info(f"Successfully processed {sample_id}")
            
        except Exception as e:
            logger.error(f"Failed to process {sample_id}: {e}")
            failed += 1
    
    logger.info(f"Dataset creation completed: {successful} successful, {failed} failed")
    return dataset

def validate_preprocessed_data(data_path: str, gene_list_path: Optional[str] = None) -> Dict[str, bool]:
    """
    Validate that preprocessed data is compatible with scFoundation.
    
    Args:
        data_path: Path to preprocessed data
        gene_list_path: Path to scFoundation gene list
        
    Returns:
        Dictionary with validation results
    """
    validation = {
        'file_exists': False,
        'file_readable': False,
        'correct_gene_count': False,
        'genes_aligned': False,
        'no_missing_values': False,
        'positive_counts': False,
        'reasonable_size': False
    }
    
    try:
        # Check file existence
        if not Path(data_path).exists():
            return validation
        validation['file_exists'] = True
        
        # Try to load data
        if data_path.endswith('.h5ad'):
            adata = sc.read_h5ad(data_path)
            data_df = pd.DataFrame(
                adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X,
                columns=adata.var_names
            )
        elif data_path.endswith('.csv'):
            data_df = pd.read_csv(data_path, index_col=0)
        else:
            logger.warning("Unsupported file format for validation")
            return validation
        
        validation['file_readable'] = True
        
        # Check gene count
        validation['correct_gene_count'] = data_df.shape[1] == SCFOUNDATION_CONSTANTS['n_genes']
        
        # Check gene alignment if gene list provided
        if gene_list_path and Path(gene_list_path).exists():
            gene_df = pd.read_csv(gene_list_path, sep='\t')
            expected_genes = set(gene_df['gene_name'])
            actual_genes = set(data_df.columns)
            validation['genes_aligned'] = expected_genes == actual_genes
        
        # Check for missing values
        validation['no_missing_values'] = not data_df.isnull().any().any()
        
        # Check for positive counts (most values should be >= 0)
        validation['positive_counts'] = (data_df >= 0).all().all()
        
        # Check reasonable size
        n_cells, n_genes = data_df.shape
        validation['reasonable_size'] = (1 <= n_cells <= 100000) and (1000 <= n_genes <= 25000)
        
    except Exception as e:
        logger.error(f"Validation error: {e}")
    
    return validation

def batch_validate_data(data_paths: List[str], gene_list_path: Optional[str] = None) -> pd.DataFrame:
    """
    Validate multiple data files.
    
    Args:
        data_paths: List of paths to validate
        gene_list_path: Path to gene list file
        
    Returns:
        DataFrame with validation results
    """
    results = []
    
    for data_path in tqdm(data_paths, desc="Validating data files"):
        validation = validate_preprocessed_data(data_path, gene_list_path)
        validation['file_path'] = data_path
        validation['file_name'] = Path(data_path).name
        results.append(validation)
    
    return pd.DataFrame(results)

def organize_embeddings_by_labels(dataset: EmbeddingDataset, 
                                label_key: str,
                                output_dir: str):
    """
    Organize embeddings by label categories.
    
    Args:
        dataset: EmbeddingDataset object
        label_key: Key in sample labels to organize by
        output_dir: Directory to save organized embeddings
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Group samples by label
    label_groups = {}
    for sample_id in dataset.list_samples():
        _, sample_info = dataset.get_sample(sample_id)
        label = sample_info['labels'].get(label_key, 'unknown')
        
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append(sample_id)
    
    # Create organized structure
    for label, sample_ids in label_groups.items():
        label_dir = output_path / label
        label_dir.mkdir(exist_ok=True)
        
        # Export embeddings for this label
        dataset.export_embeddings_matrix(
            str(label_dir / f"{label}_combined_embeddings.npy"),
            sample_ids
        )
        
        # Save sample list
        with open(label_dir / "sample_list.txt", 'w') as f:
            for sample_id in sample_ids:
                f.write(f"{sample_id}\n")
        
        logger.info(f"Organized {len(sample_ids)} samples for label '{label}'")

def create_train_test_split(dataset: EmbeddingDataset,
                          label_key: str,
                          test_fraction: float = 0.2,
                          output_dir: str = None,
                          random_seed: int = 42) -> Dict[str, List[str]]:
    """
    Create train/test split for the dataset.
    
    Args:
        dataset: EmbeddingDataset object
        label_key: Key in sample labels for stratification
        test_fraction: Fraction of data for testing
        output_dir: Optional directory to save split files
        random_seed: Random seed for reproducibility
        
    Returns:
        Dictionary with 'train' and 'test' sample IDs
    """
    np.random.seed(random_seed)
    
    # Group samples by label
    label_groups = {}
    for sample_id in dataset.list_samples():
        _, sample_info = dataset.get_sample(sample_id)
        label = sample_info['labels'].get(label_key, 'unknown')
        
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append(sample_id)
    
    # Create stratified split
    train_samples = []
    test_samples = []
    
    for label, samples in label_groups.items():
        n_test = max(1, int(len(samples) * test_fraction))
        n_train = len(samples) - n_test
        
        # Shuffle samples
        shuffled_samples = np.random.permutation(samples)
        
        train_samples.extend(shuffled_samples[:n_train])
        test_samples.extend(shuffled_samples[n_train:])
        
        logger.info(f"Label '{label}': {n_train} train, {n_test} test samples")
    
    split_info = {
        'train': list(train_samples),
        'test': list(test_samples)
    }
    
    # Save split if output directory provided
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / "train_test_split.json", 'w') as f:
            json.dump(split_info, f, indent=2)
        
        # Export embeddings for train and test sets
        dataset.export_embeddings_matrix(
            str(output_path / "train_embeddings.npy"),
            split_info['train']
        )
        
        dataset.export_embeddings_matrix(
            str(output_path / "test_embeddings.npy"),
            split_info['test']
        )
        
        logger.info(f"Saved train/test split to {output_path}")
    
    logger.info(f"Created split: {len(train_samples)} train, {len(test_samples)} test")
    return split_info

if __name__ == "__main__":
    print("scFoundation Dataset Utilities")
    print("Available functions:")
    print("- EmbeddingDataset: Manage collections of embeddings")
    print("- create_tumor_embedding_dataset: Create dataset for tumor classification")
    print("- validate_preprocessed_data: Validate data compatibility")
    print("- organize_embeddings_by_labels: Organize by categories")
    print("- create_train_test_split: Create train/test splits")
