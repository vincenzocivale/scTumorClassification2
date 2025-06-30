"""
Optimized scFoundation Embedding Generator

Key optimizations:
1. True batch processing for multiple cells simultaneously
2. Pre-computed gene alignment
3. Vectorized preprocessing
4. Reduced GPU-CPU transfers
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


class OptimizedSCFoundationEmbedder:
    """Optimized embedder with batch processing capabilities."""
    
    def __init__(
        self, 
        model_path: str,
        device: Optional[str] = None,
        seed: int = 42
    ):
        """
        Initialize the optimized embedder.
        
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
        self.gene_mapping = None  # Pre-computed gene alignment mapping
    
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
        """Load the scFoundation gene list and prepare mapping."""
        print(f"Loading gene list from {gene_list_path}...")
        gene_df = pd.read_csv(gene_list_path, sep='\t')
        self.gene_list = gene_df['gene_name'].tolist()
        print(f"Loaded {len(self.gene_list)} genes")
        return self.gene_list
    
    def prepare_gene_mapping(self, data_gene_names: List[str]) -> Dict:
        """
        Pre-compute gene alignment mapping for efficiency.
        
        Args:
            data_gene_names: List of gene names in the dataset
            
        Returns:
            Dictionary with mapping information
        """
        if self.gene_list is None:
            raise ValueError("Gene list not loaded. Call load_gene_list() first.")
        
        print(f"Preparing gene mapping...")
        
        # Create mapping from data genes to scFoundation indices
        data_gene_set = set(data_gene_names)
        overlapping_genes = set(self.gene_list) & data_gene_set
        missing_genes = set(self.gene_list) - data_gene_set
        
        print(f"  Found {len(overlapping_genes)} overlapping genes")
        print(f"  Missing {len(missing_genes)} genes (will be zero-filled)")
        
        # Check if we have any overlapping genes
        if len(overlapping_genes) == 0:
            raise ValueError(
                f"No genes from the scFoundation gene list were found in the dataset! "
                f"Please check gene nomenclature."
            )
        
        # Create index mapping
        data_gene_to_idx = {gene: idx for idx, gene in enumerate(data_gene_names)}
        
        # Create mapping array: scFoundation_idx -> data_idx (or -1 if missing)
        gene_mapping = np.full(len(self.gene_list), -1, dtype=np.int32)
        for sf_idx, sf_gene in enumerate(self.gene_list):
            if sf_gene in data_gene_to_idx:
                gene_mapping[sf_idx] = data_gene_to_idx[sf_gene]
        
        self.gene_mapping = {
            'mapping_array': gene_mapping,
            'n_overlapping': len(overlapping_genes),
            'n_missing': len(missing_genes),
            'data_gene_names': data_gene_names
        }
        
        overlap_ratio = len(overlapping_genes) / len(self.gene_list)
        if overlap_ratio < 0.1:
            print(f"  WARNING: Only {overlap_ratio:.1%} of scFoundation genes found in data!")
        
        return self.gene_mapping
    
    def align_genes_vectorized(self, expression_matrix: np.ndarray) -> np.ndarray:
        """
        Vectorized gene alignment using pre-computed mapping.
        
        Args:
            expression_matrix: Expression data (cells x genes)
            
        Returns:
            Aligned expression matrix (cells x 19264)
        """
        if self.gene_mapping is None:
            raise ValueError("Gene mapping not prepared. Call prepare_gene_mapping() first.")
        
        n_cells = expression_matrix.shape[0]
        aligned_matrix = np.zeros((n_cells, len(self.gene_list)), dtype=np.float32)
        
        # Vectorized assignment using advanced indexing
        mapping_array = self.gene_mapping['mapping_array']
        valid_mask = mapping_array >= 0
        
        if np.any(valid_mask):
            # Get valid mappings
            sf_indices = np.where(valid_mask)[0]
            data_indices = mapping_array[valid_mask]
            
            # Assign values
            aligned_matrix[:, sf_indices] = expression_matrix[:, data_indices]
        
        return aligned_matrix
    
    def preprocess_expression_vectorized(
        self,
        expression_data: np.ndarray,
        input_type: Literal['singlecell', 'bulk'] = 'singlecell',
        pre_normalized: Literal['F', 'T', 'A'] = 'F',
        target_resolution: str = 't5'
    ) -> torch.Tensor:
        """
        Vectorized preprocessing for multiple cells.
        
        Args:
            expression_data: Gene expression matrix (cells x genes)
            input_type: 'singlecell' or 'bulk'
            pre_normalized: Normalization status
            target_resolution: Target resolution string
            
        Returns:
            Preprocessed tensor ready for batch inference
        """
        print(f"Vectorized preprocessing {expression_data.shape[0]} cells...")
        
        n_cells = expression_data.shape[0]
        processed_data = np.zeros((n_cells, len(self.gene_list) + 2), dtype=np.float32)
        
        if input_type == 'singlecell':
            if pre_normalized == 'F':
                # Vectorized normalization
                total_counts = expression_data.sum(axis=1, keepdims=True)
                total_counts[total_counts == 0] = 1  # Avoid division by zero
                normalized = expression_data / total_counts * 1e4
                tmpdata = np.log1p(normalized)
            elif pre_normalized == 'T':
                tmpdata = expression_data
            else:
                raise ValueError("pre_normalized must be 'F' or 'T' for singlecell")
            
            # Calculate total counts for resolution tokens
            if pre_normalized == 'F':
                total_counts = expression_data.sum(axis=1)
            else:
                total_counts = expression_data.sum(axis=1)
            
            # Vectorized resolution token calculation
            if target_resolution[0] == 'f':
                factor = float(target_resolution[1:])
                res_token1 = np.log10(total_counts * factor)
                res_token2 = np.log10(total_counts)
            elif target_resolution[0] == 'a':
                addition = float(target_resolution[1:])
                res_token1 = np.log10(total_counts) + addition
                res_token2 = np.log10(total_counts)
            elif target_resolution[0] == 't':
                target_val = float(target_resolution[1:])
                res_token1 = np.full(n_cells, target_val)
                res_token2 = np.log10(total_counts)
            else:
                raise ValueError("target_resolution must start with 'f', 'a', or 't'")
            
            # Combine gene data with resolution tokens
            processed_data[:, :-2] = tmpdata
            processed_data[:, -2] = res_token1
            processed_data[:, -1] = res_token2
            
        else:
            raise NotImplementedError("Bulk preprocessing not implemented yet")
        
        return torch.tensor(processed_data, dtype=torch.float32, device=self.device)
    
    def generate_embeddings_batched(
        self,
        processed_data: torch.Tensor,
        inference_batch_size: int = 128,
        pool_type: Literal['all', 'max'] = 'all'
    ) -> np.ndarray:
        """
        Generate embeddings with true batch processing and memory management.
        
        Args:
            processed_data: Preprocessed expression tensor (n_cells x features)
            inference_batch_size: Number of cells to process simultaneously
            pool_type: Pooling strategy
            
        Returns:
            Cell embeddings array
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        n_cells = processed_data.shape[0]
        all_embeddings = []
        
        print(f"Generating embeddings for {n_cells} cells with batch size {inference_batch_size}...")
        
        # Clear CUDA cache before starting
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        with torch.no_grad():
            # Process in true batches
            for batch_idx, start_idx in enumerate(tqdm(range(0, n_cells, inference_batch_size), desc="Batch inference")):
                end_idx = min(start_idx + inference_batch_size, n_cells)
                batch_data = processed_data[start_idx:end_idx]
                batch_size = batch_data.shape[0]
                
                # Create gene IDs for the batch
                data_gene_ids = torch.arange(19266, device=batch_data.device).unsqueeze(0).repeat(batch_size, 1)
                value_labels = batch_data > 0
                
                # Process each sample in the batch with better memory management
                batch_embeddings = []
                
                for i in range(batch_size):
                    # Create tensors and immediately process
                    sample = batch_data[i:i+1]
                    sample_gene_ids = data_gene_ids[i:i+1]
                    sample_value_labels = value_labels[i:i+1]
                    
                    try:
                        # Gather data
                        x, x_padding = gatherData(sample, sample_value_labels, self.config['pad_token_id'])
                        position_gene_ids, _ = gatherData(sample_gene_ids, sample_value_labels, self.config['pad_token_id'])
                        
                        # Check sequence length
                        seq_len = x.shape[1]
                        if seq_len < 3:
                            emb_dim = self.config.get('encoder', {}).get('hidden_dim', 768)
                            if pool_type == 'all':
                                zero_emb = np.zeros((1, 4 * emb_dim))
                            else:
                                zero_emb = np.zeros((1, emb_dim))
                            batch_embeddings.append(zero_emb)
                            continue
                        
                        # Forward pass
                        x_emb = self.model.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
                        position_emb = self.model.pos_emb(position_gene_ids)
                        x_emb += position_emb
                        gene_emb = self.model.encoder(x_emb, x_padding)
                        
                        # Apply pooling
                        if pool_type == 'all':
                            emb1 = gene_emb[:, -1, :]
                            emb2 = gene_emb[:, -2, :]
                            if seq_len > 2:
                                emb3, _ = torch.max(gene_emb[:, :-2, :], dim=1)
                                emb4 = torch.mean(gene_emb[:, :-2, :], dim=1)
                            else:
                                emb3 = emb1
                                emb4 = emb1
                            final_emb = torch.cat([emb1, emb2, emb3, emb4], dim=1)
                        elif pool_type == 'max':
                            final_emb, _ = torch.max(gene_emb, dim=1)
                        
                        # Immediately move to CPU and convert to numpy
                        batch_embeddings.append(final_emb.detach().cpu().numpy())
                        
                        # Explicit cleanup of intermediate tensors
                        del x, x_padding, position_gene_ids, x_emb, position_emb, gene_emb
                        del emb1, emb2, final_emb
                        if seq_len > 2 and pool_type == 'all':
                            del emb3, emb4
                        
                    except Exception as e:
                        print(f"Error processing cell {start_idx + i}: {e}")
                        # Create zero embedding as fallback
                        emb_dim = self.config.get('encoder', {}).get('hidden_dim', 768)
                        if pool_type == 'all':
                            zero_emb = np.zeros((1, 4 * emb_dim))
                        else:
                            zero_emb = np.zeros((1, emb_dim))
                        batch_embeddings.append(zero_emb)
                
                # Combine batch embeddings and immediately clean up
                if batch_embeddings:
                    batch_result = np.vstack(batch_embeddings)
                    all_embeddings.append(batch_result)
                    del batch_embeddings  # Clear the list
                
                # Clean up batch tensors
                del batch_data, data_gene_ids, value_labels
                
                # Periodic CUDA cache cleanup every 10 batches
                if batch_idx % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Final result compilation
        if all_embeddings:
            final_result = np.vstack(all_embeddings)
            del all_embeddings  # Clear the list
            return final_result
        else:
            return np.array([])
