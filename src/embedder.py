"""
scFoundation Embedding Generator

A clean refactored module for generating embeddings using scFoundation models.
Supports cell and gene embeddings with HuggingFace dataset integration.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Union, List, Dict, Tuple, Literal
import warnings
from tqdm import tqdm

# Add scFoundation model path
SCFOUNDATION_PATH = Path(__file__).parent.parent / "scFoundation" / "model"
sys.path.insert(0, str(SCFOUNDATION_PATH))

try:
    from load import load_model_frommmf, gatherData, getEncoerDecoderData
    SCFOUNDATION_AVAILABLE = True
except ImportError:
    SCFOUNDATION_AVAILABLE = False
    warnings.warn("scFoundation model components not available")


class SCFoundationEmbedder:
    """Generate embeddings using scFoundation models."""
    
    def __init__(
        self, 
        model_path: str,
        device: Optional[str] = None,
        seed: int = 42
    ):
        """
        Initialize the embedder.
        
        Args:
            model_path: Path to scFoundation model checkpoint
            device: Device to use ('cuda', 'cpu', or None for auto)
            seed: Random seed for reproducibility
        """
        if not SCFOUNDATION_AVAILABLE:
            raise ImportError("scFoundation model components not available")
        
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Set seeds
        self._set_seeds(seed)
        
        # Model components (loaded lazily)
        self.model = None
        self.config = None
        self.gene_list = None
    
    def _set_seeds(self, seed: int):
        """Set random seeds for reproducibility."""
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    def load_model(self, model_type: Literal['cell', 'gene'] = 'cell'):
        """Load the scFoundation model."""
        print(f"Loading scFoundation model ({model_type} mode)...")
        
        if model_type == 'cell':
            key = 'cell'
        elif model_type == 'gene':
            key = 'gene'
        else:
            raise ValueError("model_type must be 'cell' or 'gene'")
        
        self.model, self.config = load_model_frommmf(str(self.model_path), key=key)
        self.model.eval()
        self.model.to(self.device)
        print(f"Model loaded successfully on {self.device}")
    
    def load_gene_list(self, gene_list_path: str) -> List[str]:
        """Load the scFoundation gene list."""
        print(f"Loading gene list from {gene_list_path}...")
        gene_df = pd.read_csv(gene_list_path, sep='\t')
        self.gene_list = gene_df['gene_name'].tolist()
        print(f"Loaded {len(self.gene_list)} genes")
        return self.gene_list
    
    def align_genes(self, expression_df: pd.DataFrame) -> pd.DataFrame:
        """
        Align gene expression data to scFoundation gene list.
        
        Args:
            expression_df: DataFrame with genes as columns
            
        Returns:
            Aligned DataFrame with 19264 genes
            
        Raises:
            ValueError: If no genes from the TSV are found in the AnnData
        """
        if self.gene_list is None:
            raise ValueError("Gene list not loaded. Call load_gene_list() first.")
        
        print(f"Aligning genes: {expression_df.shape[1]} → 19264 genes...")
        
        # Find missing genes and add zero columns
        missing_genes = set(self.gene_list) - set(expression_df.columns)
        overlapping_genes = set(self.gene_list) & set(expression_df.columns)
        
        print(f"  Found {len(overlapping_genes)} overlapping genes")
        print(f"  Adding {len(missing_genes)} missing genes (zero-filled)")
        
        # Check if we have any overlapping genes
        if len(overlapping_genes) == 0:
            available_genes = list(expression_df.columns)[:10]  # Show first 10 for debugging
            raise ValueError(
                f"No genes from the scFoundation gene list were found in the AnnData! "
                f"Please check gene nomenclature. "
                f"First few genes in data: {available_genes}... "
                f"First few genes in scFoundation list: {self.gene_list[:10]}..."
            )
        
        # Warn if very few genes overlap
        overlap_ratio = len(overlapping_genes) / len(self.gene_list)
        if overlap_ratio < 0.1:  # Less than 10% overlap
            print(f"  WARNING: Only {overlap_ratio:.1%} of scFoundation genes found in data!")
            print(f"  This may indicate gene nomenclature issues.")
        
        if missing_genes:
            zero_df = pd.DataFrame(
                0.0, 
                index=expression_df.index, 
                columns=list(missing_genes)
            )
            expression_df = pd.concat([expression_df, zero_df], axis=1)
        
        # Reorder to match gene list
        aligned_df = expression_df[self.gene_list]
        print(f"  Gene alignment complete: {aligned_df.shape}")
        return aligned_df
    
    def preprocess_expression(
        self,
        expression_data: np.ndarray,
        input_type: Literal['singlecell', 'bulk'] = 'singlecell',
        pre_normalized: Literal['F', 'T', 'A'] = 'F',
        target_resolution: str = 't5'
    ) -> torch.Tensor:
        """
        Preprocess expression data for scFoundation inference.
        
        Args:
            expression_data: Gene expression matrix (cells x genes)
            input_type: 'singlecell' or 'bulk'
            pre_normalized: Normalization status ('F'=False, 'T'=True, 'A'=Append)
            target_resolution: Target resolution (e.g., 't5', 'f2', 'a1')
            
        Returns:
            Preprocessed tensor ready for inference
        """
        print(f"Preprocessing {expression_data.shape[0]} cells ({input_type}, {pre_normalized}, {target_resolution})...")
        
        processed_samples = []
        
        # Process in chunks for progress logging
        chunk_size = 10000
        n_chunks = (expression_data.shape[0] + chunk_size - 1) // chunk_size
        
        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, expression_data.shape[0])
            
            if n_chunks > 1:
                print(f"  Processing chunk {chunk_idx + 1}/{n_chunks} (cells {start_idx}-{end_idx-1})...")
            
            for i in range(start_idx, end_idx):
                sample = expression_data[i, :]
                
                if input_type == 'singlecell':
                    # Single cell preprocessing
                    if pre_normalized == 'F':
                        # Normalize and log1p transform
                        total_count = sample.sum()
                        if total_count > 0:
                            normalized = sample / total_count * 1e4
                            tmpdata = np.log1p(normalized).tolist()
                        else:
                            tmpdata = sample.tolist()
                    elif pre_normalized == 'T':
                        tmpdata = sample.tolist()
                    elif pre_normalized == 'A':
                        tmpdata = sample[:-1].tolist()
                        total_count = sample[-1]
                    else:
                        raise ValueError("pre_normalized must be 'F', 'T', or 'A'")
                    
                    if pre_normalized != 'A':
                        total_count = sample.sum()
                    
                    # Add resolution tokens
                    if target_resolution[0] == 'f':
                        factor = float(target_resolution[1:])
                        res_tokens = [np.log10(total_count * factor), np.log10(total_count)]
                    elif target_resolution[0] == 'a':
                        addition = float(target_resolution[1:])
                        res_tokens = [np.log10(total_count) + addition, np.log10(total_count)]
                    elif target_resolution[0] == 't':
                        target_val = float(target_resolution[1:])
                        res_tokens = [target_val, np.log10(total_count)]
                    else:
                        raise ValueError("target_resolution must start with 'f', 'a', or 't'")
                    
                    processed_sample = tmpdata + res_tokens
                    
                elif input_type == 'bulk':
                    # Bulk preprocessing
                    tmpdata = sample.tolist()
                    if pre_normalized == 'T':
                        total_count = sample.sum()
                    elif pre_normalized == 'F':
                        total_count = np.log10(sample.sum())
                    else:
                        raise ValueError("For bulk data, pre_normalized must be 'T' or 'F'")
                    
                    processed_sample = tmpdata + [total_count, total_count]
                
                else:
                    raise ValueError("input_type must be 'singlecell' or 'bulk'")
                
                processed_samples.append(processed_sample)
        
        print(f"Preprocessing complete. Converting to tensor...")
        tensor_result = torch.tensor(processed_samples, dtype=torch.float32, device=self.device)
        print(f"Tensor created: {tensor_result.shape}")
        return tensor_result
    
    def generate_cell_embeddings(
        self,
        processed_data: torch.Tensor,
        pool_type: Literal['all', 'max'] = 'all',
        batch_size: int = 32,
        global_progress: bool = False,
        total_cells: int = None,
        start_cell: int = 0
    ) -> np.ndarray:
        """
        Generate cell embeddings from preprocessed data.
        
        Args:
            processed_data: Preprocessed expression tensor
            pool_type: Pooling strategy ('all' or 'max')
            batch_size: Batch size for processing (not used in current implementation)
            global_progress: Whether to show progress as part of global progress
            total_cells: Total number of cells for global progress
            start_cell: Starting cell index for global progress
            
        Returns:
            Cell embeddings array
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        embeddings = []
        
        with torch.no_grad():
            # Set up progress bar
            if global_progress and total_cells:
                # Use global progress tracking
                iterator = range(processed_data.shape[0])
            else:
                # Use local progress tracking
                iterator = tqdm(range(processed_data.shape[0]), desc="Generating embeddings", unit="cells")
            
            for i in iterator:
                # Update global progress if enabled
                if global_progress and hasattr(self, '_global_pbar'):
                    self._global_pbar.update(1)
                
                sample = processed_data[i:i+1]
                
                # Create gene IDs and value labels
                data_gene_ids = torch.arange(19266, device=sample.device).repeat(sample.shape[0], 1)
                value_labels = sample > 0
                
                # Gather data
                x, x_padding = gatherData(sample, value_labels, self.config['pad_token_id'])
                position_gene_ids, _ = gatherData(data_gene_ids, value_labels, self.config['pad_token_id'])
                
                # Check sequence length for pooling
                seq_len = x.shape[1]
                if seq_len < 3:
                    # Fallback for short sequences
                    emb_dim = self.config.get('encoder', {}).get('hidden_dim', 768)
                    if pool_type == 'all':
                        zero_emb = np.zeros((1, 4 * emb_dim))
                    else:
                        zero_emb = np.zeros((1, emb_dim))
                    embeddings.append(zero_emb)
                    continue
                
                # Forward pass
                x = self.model.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
                position_emb = self.model.pos_emb(position_gene_ids)
                x += position_emb
                gene_emb = self.model.encoder(x, x_padding)
                
                # Apply pooling
                if pool_type == 'all':
                    emb1 = gene_emb[:, -1, :]  # Last token
                    emb2 = gene_emb[:, -2, :]  # Second to last token
                    if seq_len > 2:
                        emb3, _ = torch.max(gene_emb[:, :-2, :], dim=1)  # Max pool
                        emb4 = torch.mean(gene_emb[:, :-2, :], dim=1)  # Mean pool
                    else:
                        emb3 = emb1
                        emb4 = emb1
                    final_emb = torch.cat([emb1, emb2, emb3, emb4], dim=1)
                elif pool_type == 'max':
                    final_emb, _ = torch.max(gene_emb, dim=1)
                
                embeddings.append(final_emb.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def generate_gene_embeddings(
        self,
        processed_data: torch.Tensor,
        batch_mode: bool = False
    ) -> np.ndarray:
        """
        Generate gene embeddings from preprocessed data.
        
        Args:
            processed_data: Preprocessed expression tensor
            batch_mode: Whether to process all samples in a single batch
            
        Returns:
            Gene embeddings array
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        self.model.to_final = None
        embeddings = []
        
        with torch.no_grad():
            if batch_mode:
                # Process all samples as a single batch
                encoder_data, encoder_position_gene_ids, encoder_data_padding, encoder_labels, \
                decoder_data, decoder_data_padding, new_data_raw, data_mask_labels, \
                decoder_position_gene_ids = getEncoerDecoderData(
                    processed_data.float(), processed_data.float(), self.config
                )
                
                out = self.model.forward(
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
                embeddings = out[:, :19264, :].contiguous().cpu().numpy()
            else:
                # Process samples individually
                for i in range(processed_data.shape[0]):
                    sample = processed_data[i:i+1]
                    
                    encoder_data, encoder_position_gene_ids, encoder_data_padding, encoder_labels, \
                    decoder_data, decoder_data_padding, new_data_raw, data_mask_labels, \
                    decoder_position_gene_ids = getEncoerDecoderData(
                        sample.float(), sample.float(), self.config
                    )
                    
                    out = self.model.forward(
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
                    out = out[:, :19264, :].contiguous()
                    embeddings.append(out.cpu().numpy())
                
                embeddings = np.vstack(embeddings)
        
        return embeddings
    
    def generate_embeddings(
        self,
        processed_data: torch.Tensor,
        pbar=None,
        start_offset: int = 0
    ) -> np.ndarray:
        """
        Generate embeddings with optional progress bar support.
        This is a wrapper method that provides compatibility with dataset_manager.
        
        Args:
            processed_data: Preprocessed expression tensor
            pbar: Optional progress bar to update
            start_offset: Starting position for progress bar (unused but kept for compatibility)
            
        Returns:
            Cell embeddings array
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        embeddings = []
        
        with torch.no_grad():
            for i in range(processed_data.shape[0]):
                # Update progress bar if provided
                if pbar is not None:
                    pbar.update(1)
                
                sample = processed_data[i:i+1]
                
                # Create gene IDs and value labels
                data_gene_ids = torch.arange(19266, device=sample.device).repeat(sample.shape[0], 1)
                value_labels = sample > 0
                
                # Gather data
                x, x_padding = gatherData(sample, value_labels, self.config['pad_token_id'])
                position_gene_ids, _ = gatherData(data_gene_ids, value_labels, self.config['pad_token_id'])
                
                # Check sequence length for pooling
                seq_len = x.shape[1]
                if seq_len < 3:
                    # Fallback for short sequences
                    emb_dim = self.config.get('encoder', {}).get('hidden_dim', 768)
                    zero_emb = np.zeros((1, 4 * emb_dim))  # Using 'all' pooling format
                    embeddings.append(zero_emb)
                    continue
                
                # Forward pass
                x = self.model.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
                position_emb = self.model.pos_emb(position_gene_ids)
                x += position_emb
                gene_emb = self.model.encoder(x, x_padding)
                
                # Apply 'all' pooling (consistent with generate_cell_embeddings)
                emb1 = gene_emb[:, -1, :]  # Last token
                emb2 = gene_emb[:, -2, :]  # Second to last token
                if seq_len > 2:
                    emb3, _ = torch.max(gene_emb[:, :-2, :], dim=1)  # Max pool
                    emb4 = torch.mean(gene_emb[:, :-2, :], dim=1)  # Mean pool
                else:
                    emb3 = emb1
                    emb4 = emb1
                final_emb = torch.cat([emb1, emb2, emb3, emb4], dim=1)
                
                embeddings.append(final_emb.cpu().numpy())
        
        return np.vstack(embeddings)
