"""
Utility functions for integrating scFoundation module with existing workflows.
This script provides helper functions for common tasks and batch processing.
"""

import os
import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path
from typing import List, Dict, Union, Optional
import logging
from tqdm import tqdm

from src.preprocess import SCFoundationProcessor, SCFoundationInference
import src.config as config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SCFoundationWorkflow:
    """
    High-level workflow class that combines preprocessing and inference
    for streamlined scFoundation analysis.
    """
    
    def __init__(self, model_path: str = None, gene_list_path: str = None):
        """
        Initialize the workflow.
        
        Args:
            model_path: Path to scFoundation model checkpoint
            gene_list_path: Path to gene list file
        """
        self.model_path = model_path or config.MODEL_CHECKPOINT_PATH
        self.gene_list_path = gene_list_path or config.GENE_LIST_PATH
        
        # Initialize components
        self.processor = SCFoundationProcessor(self.gene_list_path)
        self.inferencer = None
        
        # Create output directory
        os.makedirs(config.DEFAULT_OUTPUT_DIR, exist_ok=True)
    
    def process_and_infer(self, data_path: str, output_prefix: str = "result",
                         preprocess_params: Dict = None, inference_params: Dict = None) -> Dict:
        """
        Complete workflow: preprocess data and generate embeddings.
        
        Args:
            data_path: Path to input data
            output_prefix: Prefix for output files
            preprocess_params: Parameters for preprocessing
            inference_params: Parameters for inference
            
        Returns:
            Dictionary with paths to output files and embedding arrays
        """
        # Set default parameters
        preprocess_params = preprocess_params or {}
        inference_params = inference_params or {}
        
        # Step 1: Preprocessing
        logger.info("Starting data preprocessing...")
        processed_path = os.path.join(config.DEFAULT_OUTPUT_DIR, f"{output_prefix}_processed.h5ad")
        
        try:
            processed_data = self.processor.preprocess_data(
                data_path=data_path,
                save_path=processed_path,
                qc_min_genes=preprocess_params.get('qc_min_genes', config.DEFAULT_QC_MIN_GENES),
                qc_min_cells=preprocess_params.get('qc_min_cells', config.DEFAULT_QC_MIN_CELLS),
                plot_show=preprocess_params.get('plot_show', False)
            )
            logger.info(f"Preprocessing completed. Shape: {processed_data.shape}")
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise
        
        # Step 2: Inference
        logger.info("Starting inference...")
        if self.inferencer is None:
            self.inferencer = SCFoundationInference(self.model_path)
        
        try:
            embeddings = self.inferencer.get_embeddings(
                data_path=processed_path,
                output_type=inference_params.get('output_type', config.DEFAULT_OUTPUT_TYPE),
                input_type=inference_params.get('input_type', config.DEFAULT_INPUT_TYPE),
                **{k: v for k, v in inference_params.items() 
                   if k not in ['output_type', 'input_type']}
            )
            
            # Save embeddings
            embeddings_path = os.path.join(config.DEFAULT_OUTPUT_DIR, f"{output_prefix}_embeddings.npy")
            np.save(embeddings_path, embeddings)
            logger.info(f"Embeddings generated. Shape: {embeddings.shape}")
            
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            raise
        
        return {
            'processed_data_path': processed_path,
            'embeddings_path': embeddings_path,
            'embeddings': embeddings,
            'processed_data': processed_data
        }

def batch_process_datasets(data_dir: str, file_pattern: str = "*.h5ad",
                          output_dir: str = None, **kwargs) -> Dict[str, Dict]:
    """
    Process multiple datasets in batch.
    
    Args:
        data_dir: Directory containing datasets
        file_pattern: Pattern to match files (e.g., "*.h5ad", "*.csv")
        output_dir: Output directory
        **kwargs: Parameters passed to process_and_infer
        
    Returns:
        Dictionary mapping file names to results
    """
    output_dir = output_dir or config.DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    
    # Find files
    data_path = Path(data_dir)
    files = list(data_path.glob(file_pattern))
    
    if not files:
        logger.warning(f"No files found matching pattern {file_pattern} in {data_dir}")
        return {}
    
    logger.info(f"Found {len(files)} files to process")
    
    # Initialize workflow
    workflow = SCFoundationWorkflow()
    results = {}
    
    # Process each file
    for file_path in tqdm(files, desc="Processing datasets"):
        file_name = file_path.stem
        logger.info(f"Processing {file_name}...")
        
        try:
            result = workflow.process_and_infer(
                data_path=str(file_path),
                output_prefix=file_name,
                **kwargs
            )
            results[file_name] = result
            logger.info(f"Successfully processed {file_name}")
            
        except Exception as e:
            logger.error(f"Failed to process {file_name}: {e}")
            results[file_name] = {'error': str(e)}
    
    # Save summary
    summary_path = os.path.join(output_dir, "batch_processing_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("Batch Processing Summary\n")
        f.write("=" * 50 + "\n\n")
        
        successful = sum(1 for r in results.values() if 'error' not in r)
        f.write(f"Total files: {len(files)}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {len(files) - successful}\n\n")
        
        f.write("Results:\n")
        for name, result in results.items():
            if 'error' in result:
                f.write(f"  {name}: FAILED - {result['error']}\n")
            else:
                shape = result.get('embeddings', np.array([])).shape
                f.write(f"  {name}: SUCCESS - {shape}\n")
    
    logger.info(f"Batch processing completed. Summary saved to {summary_path}")
    return results

def compare_embeddings(embeddings_dict: Dict[str, np.ndarray], 
                      output_path: str = None) -> pd.DataFrame:
    """
    Compare embeddings from different datasets or conditions.
    
    Args:
        embeddings_dict: Dictionary mapping names to embedding arrays
        output_path: Path to save comparison results
        
    Returns:
        DataFrame with comparison metrics
    """
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.decomposition import PCA
    
    results = []
    names = list(embeddings_dict.keys())
    
    # Calculate pairwise similarities
    for i, name1 in enumerate(names):
        emb1 = embeddings_dict[name1]
        
        # Basic statistics
        stats = {
            'dataset': name1,
            'n_cells': emb1.shape[0],
            'embedding_dim': emb1.shape[1] if len(emb1.shape) > 1 else 1,
            'mean_norm': np.linalg.norm(emb1, axis=1).mean(),
            'std_norm': np.linalg.norm(emb1, axis=1).std()
        }
        
        # PCA variance explained
        if emb1.shape[0] > 1 and len(emb1.shape) > 1:
            pca = PCA(n_components=min(10, emb1.shape[1]))
            pca.fit(emb1)
            stats['pca_var_explained_top10'] = pca.explained_variance_ratio_.sum()
        
        results.append(stats)
    
    df = pd.DataFrame(results)
    
    if output_path:
        df.to_csv(output_path, index=False)
        logger.info(f"Embedding comparison saved to {output_path}")
    
    return df

def create_embedding_summary(embeddings_path: str, metadata_path: str = None,
                           output_path: str = None) -> Dict:
    """
    Create a summary report of generated embeddings.
    
    Args:
        embeddings_path: Path to embeddings numpy file
        metadata_path: Path to metadata file (optional)
        output_path: Path to save summary report
        
    Returns:
        Dictionary with summary statistics
    """
    # Load embeddings
    embeddings = np.load(embeddings_path)
    
    # Basic statistics
    summary = {
        'file_path': embeddings_path,
        'shape': embeddings.shape,
        'dtype': str(embeddings.dtype),
        'memory_usage_mb': embeddings.nbytes / (1024 * 1024),
        'mean': float(embeddings.mean()),
        'std': float(embeddings.std()),
        'min': float(embeddings.min()),
        'max': float(embeddings.max()),
        'n_zeros': int((embeddings == 0).sum()),
        'n_nans': int(np.isnan(embeddings).sum()),
        'n_infs': int(np.isinf(embeddings).sum())
    }
    
    # Per-cell statistics
    if len(embeddings.shape) >= 2:
        cell_norms = np.linalg.norm(embeddings, axis=1)
        summary.update({
            'mean_cell_norm': float(cell_norms.mean()),
            'std_cell_norm': float(cell_norms.std()),
            'min_cell_norm': float(cell_norms.min()),
            'max_cell_norm': float(cell_norms.max())
        })
    
    # Dimensionality analysis
    if len(embeddings.shape) >= 2 and embeddings.shape[0] > 1:
        from sklearn.decomposition import PCA
        
        # PCA on subset if too large
        sample_size = min(1000, embeddings.shape[0])
        sample_idx = np.random.choice(embeddings.shape[0], sample_size, replace=False)
        sample_embeddings = embeddings[sample_idx]
        
        pca = PCA()
        pca.fit(sample_embeddings)
        
        # Variance explained by top components
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        summary.update({
            'pca_var_top1': float(pca.explained_variance_ratio_[0]),
            'pca_var_top10': float(cumvar[min(9, len(cumvar)-1)]),
            'pca_var_top50': float(cumvar[min(49, len(cumvar)-1)]),
            'effective_rank': float(np.sum(pca.explained_variance_ratio_ > 0.01))
        })
    
    # Load and incorporate metadata if available
    if metadata_path and os.path.exists(metadata_path):
        try:
            if metadata_path.endswith('.csv'):
                metadata = pd.read_csv(metadata_path, index_col=0)
            elif metadata_path.endswith('.h5ad'):
                adata = sc.read_h5ad(metadata_path)
                metadata = adata.obs
            
            summary['n_metadata_samples'] = len(metadata)
            summary['metadata_columns'] = list(metadata.columns)
            
        except Exception as e:
            logger.warning(f"Could not load metadata: {e}")
    
    # Save summary
    if output_path:
        if output_path.endswith('.json'):
            import json
            with open(output_path, 'w') as f:
                # Convert numpy types to Python types for JSON serialization
                json_summary = {}
                for k, v in summary.items():
                    if isinstance(v, np.ndarray):
                        json_summary[k] = v.tolist()
                    elif hasattr(v, 'item'):
                        json_summary[k] = v.item()
                    else:
                        json_summary[k] = v
                json.dump(json_summary, f, indent=2)
        else:
            # Save as text
            with open(output_path, 'w') as f:
                f.write("Embedding Summary Report\n")
                f.write("=" * 50 + "\n\n")
                for key, value in summary.items():
                    f.write(f"{key}: {value}\n")
        
        logger.info(f"Summary saved to {output_path}")
    
    return summary

def validate_scfoundation_data(data_path: str, gene_list_path: str = None) -> Dict[str, bool]:
    """
    Validate that data is ready for scFoundation processing.
    
    Args:
        data_path: Path to data file
        gene_list_path: Path to gene list file
        
    Returns:
        Dictionary with validation results
    """
    validation = {
        'file_exists': False,
        'file_readable': False,
        'has_correct_genes': False,
        'gene_count_correct': False,
        'no_missing_values': False,
        'data_type_correct': False
    }
    
    # Check file existence
    if os.path.exists(data_path):
        validation['file_exists'] = True
        
        try:
            # Load data
            if data_path.endswith('.h5ad'):
                adata = sc.read_h5ad(data_path)
                data_df = pd.DataFrame(adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X,
                                     columns=adata.var_names)
            elif data_path.endswith('.csv'):
                data_df = pd.read_csv(data_path, index_col=0)
            else:
                logger.warning("Unsupported file format for validation")
                return validation
            
            validation['file_readable'] = True
            
            # Check gene list if provided
            if gene_list_path and os.path.exists(gene_list_path):
                gene_list_df = pd.read_csv(gene_list_path, sep='\t')
                expected_genes = set(gene_list_df['gene_name'])
                actual_genes = set(data_df.columns)
                
                validation['has_correct_genes'] = expected_genes.issubset(actual_genes) or actual_genes.issubset(expected_genes)
                validation['gene_count_correct'] = len(data_df.columns) == config.SCFOUNDATION_GENE_COUNT
            
            # Check for missing values
            validation['no_missing_values'] = not data_df.isnull().any().any()
            
            # Check data types
            validation['data_type_correct'] = data_df.dtypes.apply(lambda x: np.issubdtype(x, np.number)).all()
            
        except Exception as e:
            logger.error(f"Error during validation: {e}")
    
    return validation

if __name__ == "__main__":
    # Example usage
    print("scFoundation Utilities")
    print("=" * 50)
    
    # Example workflow
    workflow = SCFoundationWorkflow()
    
    print("Available utilities:")
    print("1. SCFoundationWorkflow - Complete preprocessing + inference")
    print("2. batch_process_datasets - Process multiple datasets")
    print("3. compare_embeddings - Compare embedding sets")
    print("4. create_embedding_summary - Analyze embeddings")
    print("5. validate_scfoundation_data - Validate data format")
    
    print("\nExample usage:")
    print("python utils.py")
