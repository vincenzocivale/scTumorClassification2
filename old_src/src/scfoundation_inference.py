"""
scFoundation Inference Module

This module provides inference capabilities for the scFoundation model.
It loads preprocessed data and generates cell or gene embeddings using the
actual scFoundation model implementation.

Key features:
- Load and use actual scFoundation model checkpoints
- Generate cell embeddings from preprocessed data
- Generate gene embeddings (individual and batch mode)
- Support for both single-cell and bulk data types
- Batch processing for large datasets
- Memory-efficient processing options

Dependencies:
- torch
- numpy
- pandas
- scanpy
- einops
- local_attention (if available)
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import scanpy as sc
from typing import Optional, Union, List, Dict, Tuple
from pathlib import Path
import logging
from tqdm import tqdm
import math
import random
from scipy.sparse import issparse

# Add scFoundation model path to Python path
SCFOUNDATION_MODEL_PATH = Path(__file__).parent.parent / "scFoundation" / "model"
sys.path.insert(0, str(SCFOUNDATION_MODEL_PATH))

try:
    from load import load_model_frommmf, gatherData, getEncoerDecoderData
    from pretrainmodels import select_model
    SCFOUNDATION_AVAILABLE = True
except ImportError as e:
    SCFOUNDATION_AVAILABLE = False
    logging.warning(f"scFoundation model imports failed: {e}")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SCFoundationInference:
    """
    Main inference class for scFoundation model.
    
    This class handles:
    - Loading scFoundation model checkpoints
    - Preprocessing data for inference
    - Generating cell and gene embeddings
    - Batch processing capabilities
    """
    
    def __init__(self, model_path: str, device: str = 'auto', seed: int = 42):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to the scFoundation model checkpoint
            device: Device to use ('cuda', 'cpu', or 'auto')
            seed: Random seed for reproducibility
        """
        if not SCFOUNDATION_AVAILABLE:
            raise ImportError("scFoundation model components not available. Check model path and dependencies.")
        
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Set random seeds
        self._set_seeds(seed)
        
        # Model components
        self.model = None
        self.config = None
        self.gene_list = None
        
        logger.info(f"Initialized SCFoundationInference with device: {self.device}")
    
    def _set_seeds(self, seed: int):
        """Set random seeds for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    def load_model(self, model_type: str = 'cell'):
        """
        Load the scFoundation model.
        
        Args:
            model_type: Type of model to load ('cell', 'gene', 'rde')
                - 'cell': For cell embeddings
                - 'gene': For gene embeddings
                - 'rde': For read depth enhancement
        """
        logger.info(f"Loading scFoundation model from {self.model_path}")
        logger.info(f"Model type: {model_type}")
        
        try:
            # Load model using scFoundation's load function
            if model_type == 'rde':
                key = 'rde'
            elif model_type in ['gene', 'gene_batch']:
                key = 'gene'
            else:
                key = 'cell'
            
            self.model, self.config = load_model_frommmf(str(self.model_path), key)
            self.model.eval()
            self.model = self.model.to(self.device)
            
            logger.info("Model loaded successfully")
            logger.info(f"Model config: {self.config}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def load_gene_list(self, gene_list_path: Optional[str] = None) -> List[str]:
        """
        Load the scFoundation gene list.
        
        Args:
            gene_list_path: Path to gene list file. If None, uses default from scFoundation.
            
        Returns:
            List of gene names
        """
        if gene_list_path is None:
            gene_list_path = SCFOUNDATION_MODEL_PATH / "OS_scRNA_gene_index.19264.tsv"
        
        try:
            gene_df = pd.read_csv(gene_list_path, sep='\t')
            self.gene_list = gene_df['gene_name'].tolist()
            logger.info(f"Loaded {len(self.gene_list)} genes from gene list")
            return self.gene_list
        except Exception as e:
            logger.error(f"Failed to load gene list: {e}")
            raise
    
    def preprocess_for_inference(self, data: Union[np.ndarray, pd.DataFrame], 
                                input_type: str = 'singlecell',
                                pre_normalized: str = 'F',
                                tgt_high_res: str = 't4') -> torch.Tensor:
        """
        Preprocess data for scFoundation inference.
        
        Args:
            data: Input expression data (cells x genes)
            input_type: Type of input ('singlecell', 'bulk')
            pre_normalized: Normalization status ('F', 'T', 'A')
            tgt_high_res: Target high resolution for single-cell data
            
        Returns:
            Preprocessed tensor ready for model inference
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        processed_batches = []
        
        for i in range(data.shape[0]):
            sample_data = data[i, :]
            
            if input_type == 'singlecell':
                # Single-cell preprocessing
                if pre_normalized == 'F':
                    # Normalize to 10k counts and log1p transform
                    total_count = sample_data.sum()
                    if total_count > 0:
                        normalized = sample_data / total_count * 1e4
                        tmpdata = np.log1p(normalized).tolist()
                    else:
                        tmpdata = sample_data.tolist()
                elif pre_normalized == 'T':
                    # Already normalized
                    tmpdata = sample_data.tolist()
                elif pre_normalized == 'A':
                    # Append mode - total count is at the end
                    tmpdata = sample_data[:-1].tolist()
                else:
                    raise ValueError("pre_normalized must be 'F', 'T', or 'A'")
                
                # Calculate total count for resolution tokens
                if pre_normalized == 'A':
                    total_count = sample_data[-1]
                else:
                    total_count = sample_data.sum()
                
                # Add resolution tokens based on target high resolution
                if tgt_high_res.startswith('f'):
                    # Fold change
                    factor = float(tgt_high_res[1:])
                    target_token = np.log10(total_count * factor) if total_count > 0 else 0
                    source_token = np.log10(total_count) if total_count > 0 else 0
                elif tgt_high_res.startswith('a'):
                    # Addition
                    addition = float(tgt_high_res[1:])
                    target_token = np.log10(total_count) + addition if total_count > 0 else addition
                    source_token = np.log10(total_count) if total_count > 0 else 0
                elif tgt_high_res.startswith('t'):
                    # Target value
                    target_token = float(tgt_high_res[1:])
                    source_token = np.log10(total_count) if total_count > 0 else 0
                else:
                    raise ValueError("tgt_high_res must start with 'f', 'a', or 't'")
                
                # Combine data with resolution tokens
                processed_sample = torch.tensor(tmpdata + [target_token, source_token], 
                                              dtype=torch.float32)
                
            elif input_type == 'bulk':
                # Bulk preprocessing
                if pre_normalized == 'T':
                    total_count = sample_data.sum()
                elif pre_normalized == 'F':
                    total_count = np.log10(sample_data.sum()) if sample_data.sum() > 0 else 0
                else:
                    raise ValueError("For bulk data, pre_normalized must be 'T' or 'F'")
                
                # Add total count tokens (both T and S tokens)
                tmpdata = sample_data.tolist()
                processed_sample = torch.tensor(tmpdata + [total_count, total_count], 
                                              dtype=torch.float32)
            else:
                raise ValueError("input_type must be 'singlecell' or 'bulk'")
            
            processed_batches.append(processed_sample.unsqueeze(0))
        
        # Combine all samples
        processed_tensor = torch.cat(processed_batches, dim=0)
        return processed_tensor.to(self.device)
    
    def generate_cell_embeddings(self, data: torch.Tensor, 
                                pool_type: str = 'all') -> np.ndarray:
        """
        Generate cell embeddings using the scFoundation model.
        
        Args:
            data: Preprocessed data tensor
            pool_type: Pooling strategy ('all', 'max')
            
        Returns:
            Cell embeddings as numpy array
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        embeddings = []
        
        with torch.no_grad():
            for i in tqdm(range(data.shape[0]), desc="Generating cell embeddings"):
                sample = data[i:i+1]
                
                # Create value labels and data gene IDs
                value_labels = sample > 0
                data_gene_ids = torch.arange(19266, device=sample.device).repeat(sample.shape[0], 1)
                
                # Gather data using scFoundation's function
                x, x_padding = gatherData(sample, value_labels, self.config['pad_token_id'])
                position_gene_ids, _ = gatherData(data_gene_ids, value_labels, self.config['pad_token_id'])
                
                # Forward pass through model
                x = self.model.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
                position_emb = self.model.pos_emb(position_gene_ids)
                x += position_emb
                
                # Get encoder output
                gene_emb = self.model.encoder(x, x_padding)
                
                # Apply pooling strategy - check tensor dimensions first
                seq_len = gene_emb.shape[1]
                if seq_len < 3:
                    # Not enough tokens for proper pooling, use zero embedding
                    logger.warning(f"Sample {i} has only {seq_len} tokens, using fallback embedding")
                    emb_dim = gene_emb.shape[2]
                    gene_emb1 = gene_emb[:, -1, :] if seq_len >= 1 else torch.zeros(1, emb_dim, device=gene_emb.device)
                    gene_emb2 = gene_emb[:, -2, :] if seq_len >= 2 else gene_emb1
                    gene_emb3 = gene_emb1  # Fallback to last token
                    gene_emb4 = gene_emb1  # Fallback to last token
                else:
                    gene_emb1 = gene_emb[:, -1, :]  # Last token
                    gene_emb2 = gene_emb[:, -2, :]  # Second to last token
                    gene_emb3, _ = torch.max(gene_emb[:, :-2, :], dim=1)  # Max pooling
                    gene_emb4 = torch.mean(gene_emb[:, :-2, :], dim=1)  # Mean pooling
                
                if pool_type == 'all':
                    # Concatenate all pooling methods
                    final_emb = torch.cat([gene_emb1, gene_emb2, gene_emb3, gene_emb4], dim=1)
                elif pool_type == 'max':
                    # Max pooling only
                    final_emb, _ = torch.max(gene_emb, dim=1)
                else:
                    raise ValueError("pool_type must be 'all' or 'max'")
                
                embeddings.append(final_emb.cpu().numpy())
        
        return np.concatenate(embeddings, axis=0)
    
    def generate_gene_embeddings(self, data: torch.Tensor, 
                                batch_mode: bool = False) -> np.ndarray:
        """
        Generate gene embeddings using the scFoundation model.
        
        Args:
            data: Preprocessed data tensor
            batch_mode: Whether to process all cells as a single batch (max 5 cells)
            
        Returns:
            Gene embeddings as numpy array
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if batch_mode and data.shape[0] > 5:
            raise ValueError("Batch mode supports maximum 5 cells")
        
        with torch.no_grad():
            if batch_mode:
                # Process all cells together
                logger.info(f"Generating gene embeddings in batch mode for {data.shape[0]} cells")
                
                # Set model to gene embedding mode
                self.model.to_final = None
                
                # Get encoder-decoder data
                encoder_data, encoder_position_gene_ids, encoder_data_padding, encoder_labels, \
                decoder_data, decoder_data_padding, new_data_raw, data_mask_labels, \
                decoder_position_gene_ids = getEncoerDecoderData(data, data, self.config)
                
                # Forward pass
                output = self.model.forward(
                    x=encoder_data,
                    padding_label=encoder_data_padding,
                    encoder_position_gene_ids=encoder_position_gene_ids,
                    encoder_labels=encoder_labels,
                    decoder_data=decoder_data,
                    mask_gene_name=False,
                    mask_labels=None,
                    decoder_position_gene_ids=decoder_position_gene_ids,
                    decoder_data_padding_labels=decoder_data_padding,
                )
                
                # Extract gene embeddings (first 19264 positions)
                gene_embeddings = output[:, :19264, :].contiguous()
                return gene_embeddings.cpu().numpy()
            
            else:
                # Process cells individually
                embeddings = []
                
                for i in tqdm(range(data.shape[0]), desc="Generating gene embeddings"):
                    sample = data[i:i+1]
                    
                    # Set model to gene embedding mode
                    self.model.to_final = None
                    
                    # Get encoder-decoder data
                    encoder_data, encoder_position_gene_ids, encoder_data_padding, encoder_labels, \
                    decoder_data, decoder_data_padding, new_data_raw, data_mask_labels, \
                    decoder_position_gene_ids = getEncoerDecoderData(sample, sample, self.config)
                    
                    # Forward pass
                    output = self.model.forward(
                        x=encoder_data,
                        padding_label=encoder_data_padding,
                        encoder_position_gene_ids=encoder_position_gene_ids,
                        encoder_labels=encoder_labels,
                        decoder_data=decoder_data,
                        mask_gene_name=False,
                        mask_labels=None,
                        decoder_position_gene_ids=decoder_position_gene_ids,
                        decoder_data_padding_labels=decoder_data_padding,
                    )
                    
                    # Extract gene embeddings (first 19264 positions)
                    gene_embeddings = output[:, :19264, :].contiguous()
                    embeddings.append(gene_embeddings.cpu().numpy())
                
                return np.concatenate(embeddings, axis=0)
    
    def process_dataset(self, data_path: str, 
                       output_path: str,
                       output_type: str = 'cell',
                       input_type: str = 'singlecell',
                       batch_size: int = 100,
                       **kwargs) -> str:
        """
        Process an entire dataset and generate embeddings.
        
        Args:
            data_path: Path to input data file
            output_path: Path to save embeddings
            output_type: Type of embeddings ('cell', 'gene', 'gene_batch')
            input_type: Type of input data ('singlecell', 'bulk')
            batch_size: Batch size for processing
            **kwargs: Additional parameters for preprocessing
            
        Returns:
            Path to saved embeddings file
        """
        logger.info(f"Processing dataset: {data_path}")
        logger.info(f"Output type: {output_type}, Input type: {input_type}")
        
        # Load data
        if data_path.endswith('.h5ad'):
            adata = sc.read_h5ad(data_path)
            if issparse(adata.X):
                data_df = pd.DataFrame(adata.X.toarray(), 
                                     index=adata.obs_names, 
                                     columns=adata.var_names)
            else:
                data_df = pd.DataFrame(adata.X, 
                                     index=adata.obs_names, 
                                     columns=adata.var_names)
        elif data_path.endswith('.csv'):
            data_df = pd.read_csv(data_path, index_col=0)
        elif data_path.endswith('.npy'):
            data_array = np.load(data_path)
            data_df = pd.DataFrame(data_array)
        else:
            raise ValueError("Unsupported file format. Use .h5ad, .csv, or .npy")
        
        logger.info(f"Loaded data with shape: {data_df.shape}")
        
        # Load model if not already loaded
        if self.model is None:
            model_type = 'gene' if output_type.startswith('gene') else 'cell'
            self.load_model(model_type)
        
        # Process in batches for large datasets
        all_embeddings = []
        n_samples = data_df.shape[0]
        
        for start_idx in tqdm(range(0, n_samples, batch_size), desc="Processing batches"):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_data = data_df.iloc[start_idx:end_idx]
            
            # Preprocess batch
            processed_batch = self.preprocess_for_inference(
                batch_data, 
                input_type=input_type,
                **{k: v for k, v in kwargs.items() if k in ['pre_normalized', 'tgt_high_res']}
            )
            
            # Generate embeddings
            if output_type == 'cell':
                batch_embeddings = self.generate_cell_embeddings(
                    processed_batch, 
                    pool_type=kwargs.get('pool_type', 'all')
                )
            elif output_type == 'gene':
                batch_embeddings = self.generate_gene_embeddings(
                    processed_batch, 
                    batch_mode=False
                )
            elif output_type == 'gene_batch':
                if batch_data.shape[0] > 5:
                    logger.warning(f"Batch size {batch_data.shape[0]} > 5 for gene_batch mode. Processing in chunks of 5.")
                    chunk_embeddings = []
                    for chunk_start in range(0, batch_data.shape[0], 5):
                        chunk_end = min(chunk_start + 5, batch_data.shape[0])
                        chunk_processed = processed_batch[chunk_start:chunk_end]
                        chunk_emb = self.generate_gene_embeddings(chunk_processed, batch_mode=True)
                        chunk_embeddings.append(chunk_emb)
                    batch_embeddings = np.concatenate(chunk_embeddings, axis=0)
                else:
                    batch_embeddings = self.generate_gene_embeddings(
                        processed_batch, 
                        batch_mode=True
                    )
            else:
                raise ValueError("output_type must be 'cell', 'gene', or 'gene_batch'")
            
            all_embeddings.append(batch_embeddings)
        
        # Combine all batches
        final_embeddings = np.concatenate(all_embeddings, axis=0)
        
        # Save embeddings
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.save(output_path, final_embeddings)
        
        logger.info(f"Saved embeddings with shape {final_embeddings.shape} to {output_path}")
        return output_path

def create_embedding_dataset(data_paths: List[str], 
                           output_dir: str,
                           model_path: str,
                           embedding_type: str = 'cell',
                           labels: Optional[List[str]] = None,
                           **kwargs) -> Dict[str, str]:
    """
    Create a dataset of embeddings from multiple data files.
    
    Args:
        data_paths: List of paths to preprocessed data files
        output_dir: Directory to save embeddings
        model_path: Path to scFoundation model checkpoint
        embedding_type: Type of embeddings to generate ('cell', 'gene', 'gene_batch')
        labels: Optional labels for each data file
        **kwargs: Additional parameters for processing
        
    Returns:
        Dictionary mapping data file names to embedding file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize inference engine
    inferencer = SCFoundationInference(model_path)
    inferencer.load_gene_list()
    
    results = {}
    
    for i, data_path in enumerate(data_paths):
        # Generate output filename
        base_name = Path(data_path).stem
        if labels and i < len(labels):
            output_name = f"{labels[i]}_{base_name}_{embedding_type}_embeddings.npy"
        else:
            output_name = f"{base_name}_{embedding_type}_embeddings.npy"
        
        output_path = os.path.join(output_dir, output_name)
        
        try:
            # Process dataset
            saved_path = inferencer.process_dataset(
                data_path=data_path,
                output_path=output_path,
                output_type=embedding_type,
                **kwargs
            )
            results[base_name] = saved_path
            logger.info(f"Successfully processed {base_name}")
            
        except Exception as e:
            logger.error(f"Failed to process {data_path}: {e}")
            results[base_name] = None
    
    # Save metadata
    metadata = {
        'embedding_type': embedding_type,
        'model_path': model_path,
        'parameters': kwargs,
        'results': results
    }
    
    import json
    metadata_path = os.path.join(output_dir, 'embedding_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Created embedding dataset in {output_dir}")
    logger.info(f"Metadata saved to {metadata_path}")
    
    return results

if __name__ == "__main__":
    # Example usage
    print("scFoundation Inference Module")
    print("Available for creating embedding datasets from preprocessed data")
