"""
Example script demonstrating how to use the scFoundation inference module
to generate cell and gene embeddings from preprocessed data.

This script shows:
1. Loading preprocessed data
2. Generating different types of embeddings
3. Creating embedding datasets
4. Batch processing of multiple files
"""

import os
import sys
import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from scfoundation_inference import SCFoundationInference, create_embedding_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_example_data():
    """Create example preprocessed data for demonstration."""
    logger.info("Creating example preprocessed data...")
    
    # Create output directory
    os.makedirs("example_data", exist_ok=True)
    
    # Generate synthetic preprocessed data with 19264 genes (scFoundation standard)
    n_cells_list = [100, 200, 150]
    n_genes = 19264
    
    datasets = []
    
    for i, n_cells in enumerate(n_cells_list):
        # Generate synthetic expression data
        np.random.seed(42 + i)
        
        # Create realistic single-cell expression pattern
        expression_data = np.random.negative_binomial(n=5, p=0.3, size=(n_cells, n_genes))
        
        # Add some cell type structure
        cell_types = np.random.choice(['TypeA', 'TypeB', 'TypeC'], n_cells)
        
        # Create cell and gene names
        cell_names = [f"Dataset{i}_Cell_{j:04d}" for j in range(n_cells)]
        gene_names = [f"GENE_{j:05d}" for j in range(n_genes)]
        
        # Create AnnData object
        adata = sc.AnnData(expression_data.astype(np.float32))
        adata.obs_names = cell_names
        adata.var_names = gene_names
        adata.obs['cell_type'] = cell_types
        adata.obs['dataset'] = f"dataset_{i}"
        
        # Add some metadata
        adata.obs['n_genes'] = np.array(expression_data > 0).sum(axis=1)
        adata.obs['total_counts'] = expression_data.sum(axis=1)
        
        # Save dataset
        output_path = f"example_data/preprocessed_dataset_{i}.h5ad"
        adata.write_h5ad(output_path)
        datasets.append(output_path)
        
        logger.info(f"Created dataset {i} with {n_cells} cells, saved to {output_path}")
    
    return datasets

def example_single_dataset_inference():
    """Example of generating embeddings for a single dataset."""
    logger.info("\n" + "="*60)
    logger.info("SINGLE DATASET INFERENCE EXAMPLE")
    logger.info("="*60)
    
    # Note: You need to provide the actual model path
    model_path = "path/to/scfoundation/models.ckpt"  # Update this path
    
    # Check if model exists
    if not os.path.exists(model_path):
        logger.warning(f"Model not found at {model_path}")
        logger.info("Please download the scFoundation model and update the path")
        logger.info("Model download: https://hopebio2020.sharepoint.com/:f:/s/PublicSharedfiles/EmUQnvZMETlDvoCaBduCNeIBQArcOrd8T8iEpiGofFZ9CQ")
        return
    
    # Create example data
    datasets = setup_example_data()
    
    try:
        # Initialize inference engine
        inferencer = SCFoundationInference(model_path, device='auto')
        
        # Load gene list
        inferencer.load_gene_list()
        
        # Load model for cell embeddings
        inferencer.load_model(model_type='cell')
        
        # Process first dataset
        data_path = datasets[0]
        
        # Generate cell embeddings
        logger.info("Generating cell embeddings...")
        cell_embeddings_path = inferencer.process_dataset(
            data_path=data_path,
            output_path="example_data/cell_embeddings.npy",
            output_type='cell',
            input_type='singlecell',
            pre_normalized='F',  # Not pre-normalized
            tgt_high_res='t4',   # Target high resolution
            pool_type='all'      # Use all pooling methods
        )
        
        # Load and inspect embeddings
        embeddings = np.load(cell_embeddings_path)
        logger.info(f"Cell embeddings shape: {embeddings.shape}")
        logger.info(f"Cell embeddings saved to: {cell_embeddings_path}")
        
        # Generate gene embeddings (for smaller subset)
        logger.info("Generating gene embeddings...")
        
        # Load small subset for gene embeddings (memory intensive)
        adata = sc.read_h5ad(data_path)
        small_subset = adata[:10, :]  # Only 10 cells
        small_subset.write_h5ad("example_data/small_subset.h5ad")
        
        # Load model for gene embeddings
        inferencer.load_model(model_type='gene')
        
        gene_embeddings_path = inferencer.process_dataset(
            data_path="example_data/small_subset.h5ad",
            output_path="example_data/gene_embeddings.npy",
            output_type='gene',
            input_type='singlecell',
            pre_normalized='F',
            tgt_high_res='t4'
        )
        
        gene_embeddings = np.load(gene_embeddings_path)
        logger.info(f"Gene embeddings shape: {gene_embeddings.shape}")
        logger.info(f"Gene embeddings saved to: {gene_embeddings_path}")
        
        logger.info("Single dataset inference completed successfully!")
        
    except Exception as e:
        logger.error(f"Single dataset inference failed: {e}")
        logger.info("This is expected if the model checkpoint is not available")

def example_batch_processing():
    """Example of batch processing multiple datasets."""
    logger.info("\n" + "="*60)
    logger.info("BATCH PROCESSING EXAMPLE")
    logger.info("="*60)
    
    model_path = "path/to/scfoundation/models.ckpt"  # Update this path
    
    if not os.path.exists(model_path):
        logger.warning(f"Model not found at {model_path}")
        logger.info("Creating placeholder example for batch processing workflow")
        
        # Show the workflow without actual inference
        datasets = setup_example_data()
        
        logger.info("Batch processing workflow:")
        logger.info(f"1. Found {len(datasets)} datasets to process")
        for i, dataset in enumerate(datasets):
            logger.info(f"   Dataset {i}: {dataset}")
        
        logger.info("2. Would process each dataset to generate embeddings")
        logger.info("3. Would save embeddings with metadata")
        
        logger.info("To run actual batch processing:")
        logger.info("- Download scFoundation model checkpoint")
        logger.info("- Update model_path in this script")
        logger.info("- Run this function again")
        return
    
    try:
        # Create example datasets
        datasets = setup_example_data()
        
        # Create embedding dataset
        logger.info("Creating embedding dataset...")
        
        results = create_embedding_dataset(
            data_paths=datasets,
            output_dir="example_data/embeddings/",
            model_path=model_path,
            embedding_type='cell',
            labels=['control', 'treatment_1', 'treatment_2'],
            input_type='singlecell',
            pre_normalized='F',
            tgt_high_res='t4',
            pool_type='all',
            batch_size=50  # Process 50 cells at a time
        )
        
        logger.info("Batch processing results:")
        for dataset_name, embedding_path in results.items():
            if embedding_path:
                embeddings = np.load(embedding_path)
                logger.info(f"  {dataset_name}: {embeddings.shape} -> {embedding_path}")
            else:
                logger.info(f"  {dataset_name}: Failed")
        
        logger.info("Batch processing completed successfully!")
        
    except Exception as e:
        logger.error(f"Batch processing failed: {e}")

def example_different_embedding_types():
    """Example of generating different types of embeddings."""
    logger.info("\n" + "="*60)
    logger.info("DIFFERENT EMBEDDING TYPES EXAMPLE")
    logger.info("="*60)
    
    model_path = "path/to/scfoundation/models.ckpt"  # Update this path
    
    if not os.path.exists(model_path):
        logger.warning("Model not found - showing workflow only")
        
        # Show different embedding types available
        embedding_types = {
            'cell': {
                'description': 'Cell-level embeddings',
                'shape': '(n_cells, embedding_dim)',
                'use_cases': ['Cell clustering', 'Cell type classification', 'Trajectory analysis']
            },
            'gene': {
                'description': 'Gene-level embeddings (per cell)',
                'shape': '(n_cells, 19264, embedding_dim)',
                'use_cases': ['Gene expression imputation', 'Gene regulatory networks']
            },
            'gene_batch': {
                'description': 'Gene-level embeddings (batch processed)',
                'shape': '(n_cells, 19264, embedding_dim)',
                'use_cases': ['Comparative analysis', 'Perturbation studies (≤5 cells)']
            }
        }
        
        logger.info("Available embedding types:")
        for emb_type, info in embedding_types.items():
            logger.info(f"\n{emb_type.upper()}:")
            logger.info(f"  Description: {info['description']}")
            logger.info(f"  Output shape: {info['shape']}")
            logger.info(f"  Use cases: {', '.join(info['use_cases'])}")
        
        return
    
    try:
        # Create small example dataset
        datasets = setup_example_data()
        
        # Initialize inference engine
        inferencer = SCFoundationInference(model_path)
        inferencer.load_gene_list()
        
        # Test different embedding types
        embedding_types = ['cell', 'gene', 'gene_batch']
        
        for emb_type in embedding_types:
            logger.info(f"\nGenerating {emb_type} embeddings...")
            
            # Use smaller dataset for gene embeddings
            if emb_type.startswith('gene'):
                # Create tiny dataset for gene embeddings
                adata = sc.read_h5ad(datasets[0])
                tiny_subset = adata[:3, :]  # Only 3 cells for gene batch mode
                input_path = f"example_data/tiny_subset_{emb_type}.h5ad"
                tiny_subset.write_h5ad(input_path)
            else:
                input_path = datasets[0]
            
            # Load appropriate model
            model_type = 'gene' if emb_type.startswith('gene') else 'cell'
            inferencer.load_model(model_type)
            
            # Generate embeddings
            output_path = f"example_data/{emb_type}_embeddings_example.npy"
            
            inferencer.process_dataset(
                data_path=input_path,
                output_path=output_path,
                output_type=emb_type,
                input_type='singlecell',
                pre_normalized='F',
                tgt_high_res='t4',
                batch_size=10 if emb_type == 'cell' else 3
            )
            
            # Load and report
            embeddings = np.load(output_path)
            logger.info(f"  {emb_type} embeddings shape: {embeddings.shape}")
            logger.info(f"  Memory usage: {embeddings.nbytes / 1024**2:.2f} MB")
        
        logger.info("Different embedding types example completed!")
        
    except Exception as e:
        logger.error(f"Different embedding types example failed: {e}")

def analyze_embeddings():
    """Example of analyzing generated embeddings."""
    logger.info("\n" + "="*60)
    logger.info("EMBEDDING ANALYSIS EXAMPLE")
    logger.info("="*60)
    
    # Look for existing embeddings
    embedding_files = []
    for file in os.listdir("example_data"):
        if file.endswith("_embeddings.npy"):
            embedding_files.append(os.path.join("example_data", file))
    
    if not embedding_files:
        logger.info("No embedding files found. Run the inference examples first.")
        return
    
    for emb_file in embedding_files:
        logger.info(f"\nAnalyzing {emb_file}:")
        
        try:
            embeddings = np.load(emb_file)
            
            # Basic statistics
            logger.info(f"  Shape: {embeddings.shape}")
            logger.info(f"  Data type: {embeddings.dtype}")
            logger.info(f"  Memory usage: {embeddings.nbytes / 1024**2:.2f} MB")
            logger.info(f"  Value range: [{embeddings.min():.4f}, {embeddings.max():.4f}]")
            logger.info(f"  Mean: {embeddings.mean():.4f}")
            logger.info(f"  Std: {embeddings.std():.4f}")
            
            # Check for any issues
            n_nans = np.isnan(embeddings).sum()
            n_infs = np.isinf(embeddings).sum()
            if n_nans > 0:
                logger.warning(f"  Contains {n_nans} NaN values")
            if n_infs > 0:
                logger.warning(f"  Contains {n_infs} infinite values")
            
            # Dimensionality analysis for 2D embeddings
            if len(embeddings.shape) == 2:
                # Calculate pairwise distances (sample)
                from sklearn.metrics.pairwise import euclidean_distances
                sample_size = min(100, embeddings.shape[0])
                sample_emb = embeddings[:sample_size]
                distances = euclidean_distances(sample_emb)
                
                logger.info(f"  Pairwise distances (sample): mean={distances.mean():.4f}, std={distances.std():.4f}")
                
                # PCA analysis
                try:
                    from sklearn.decomposition import PCA
                    pca = PCA(n_components=min(10, embeddings.shape[1]))
                    pca.fit(sample_emb)
                    logger.info(f"  PCA variance explained (top 10): {pca.explained_variance_ratio_.sum():.4f}")
                except ImportError:
                    logger.info("  PCA analysis skipped (sklearn not available)")
            
        except Exception as e:
            logger.error(f"  Error analyzing {emb_file}: {e}")

def main():
    """Main function to run all examples."""
    logger.info("scFoundation Inference Module Examples")
    logger.info("=" * 60)
    
    # Create output directory
    os.makedirs("example_data", exist_ok=True)
    
    logger.info("This script demonstrates:")
    logger.info("1. Single dataset inference")
    logger.info("2. Batch processing of multiple datasets")
    logger.info("3. Different embedding types")
    logger.info("4. Embedding analysis")
    
    logger.info("\nNOTE: To run actual inference, you need:")
    logger.info("- scFoundation model checkpoint (models.ckpt)")
    logger.info("- Update the model_path variable in this script")
    logger.info("- Ensure all dependencies are installed")
    
    # Run examples
    try:
        example_single_dataset_inference()
        example_batch_processing()
        example_different_embedding_types()
        analyze_embeddings()
        
        logger.info("\n" + "="*60)
        logger.info("ALL EXAMPLES COMPLETED")
        logger.info("="*60)
        logger.info("Check the example_data/ directory for outputs")
        
    except KeyboardInterrupt:
        logger.info("Examples interrupted by user")
    except Exception as e:
        logger.error(f"Examples failed: {e}")

if __name__ == "__main__":
    main()
