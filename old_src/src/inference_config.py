"""
Configuration file for scFoundation inference module.

This file contains default parameters and paths for the inference module.
Modify these values according to your setup and requirements.
"""

import os
from pathlib import Path

# Model and data paths
SCFOUNDATION_MODEL_PATH = "scFoundation/model/models/models.ckpt"
GENE_LIST_PATH = "/model/scFoundation/OS_scRNA_gene_index.19264.tsv"

# Default processing parameters
DEFAULT_PARAMS = {
    # Input/Output types
    'input_type': 'singlecell',  # 'singlecell' or 'bulk'
    'output_type': 'cell',       # 'cell', 'gene', or 'gene_batch'
    
    # Preprocessing parameters
    'pre_normalized': 'F',       # 'F' (not normalized), 'T' (normalized), 'A' (append mode)
    'tgt_high_res': 't4',        # Target high resolution (e.g., 't4', 'f2', 'a1.5')
    'pool_type': 'all',          # 'all' (concatenate all pooling) or 'max' (max pooling only)
    
    # Processing parameters
    'batch_size': 100,           # Batch size for processing large datasets
    'device': 'auto',            # 'auto', 'cuda', or 'cpu'
    'seed': 42,                  # Random seed for reproducibility
}

# Model-specific constants
SCFOUNDATION_CONSTANTS = {
    'n_genes': 19264,            # Number of genes in scFoundation
    'n_extended': 19266,         # With resolution tokens
    'max_gene_batch_cells': 5,   # Maximum cells for gene_batch mode
}

# Memory and performance settings
PERFORMANCE_SETTINGS = {
    'large_dataset_threshold': 10000,     # Cells threshold for large dataset handling
    'memory_efficient_threshold': 50000,  # Cells threshold for memory-efficient processing
    'max_cells_in_memory': 1000,         # Maximum cells to process in memory at once
    'chunk_size_gene_embeddings': 5,     # Chunk size for gene embedding processing
}

# Output settings
OUTPUT_SETTINGS = {
    'save_format': 'npy',        # Format for saving embeddings ('npy', 'h5', 'csv')
    'compression': True,         # Whether to use compression when saving
    'include_metadata': True,    # Whether to save metadata alongside embeddings
    'create_summary': True,      # Whether to create summary files
}

def get_config_summary():
    """Get a summary of current configuration."""
    return {
        'model_path': SCFOUNDATION_MODEL_PATH,
        'gene_list_path': GENE_LIST_PATH,
        'default_params': DEFAULT_PARAMS,
        'performance_settings': PERFORMANCE_SETTINGS,
        'output_settings': OUTPUT_SETTINGS,
        'constants': SCFOUNDATION_CONSTANTS
    }
