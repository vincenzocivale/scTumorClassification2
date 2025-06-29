"""
Example usage of scFoundation embedding generation modules

This script demonstrates how to use the refactored scFoundation modules
to generate embeddings and save them as HuggingFace datasets.
"""

from pathlib import Path
from src.dataset_manager import EmbeddingDatasetManager


def main():
    """Example usage of the embedding generation pipeline."""
    
    # Configuration
    model_path = "model/scFoundation/models1.ckpt"
    gene_list_path = "scFoundation/OS_scRNA_gene_index.19264.tsv"
    data_path = "datasets/lung_cell_atlas.h5ad"
    output_dir = "datasets/interim/lung"
    
    # Initialize dataset manager
    manager = EmbeddingDatasetManager(
        model_path=model_path,
        gene_list_path=gene_list_path,
        output_dir=output_dir,
        device='cuda'  # or 'cpu'
    )
    
    # Process data and generate embeddings
    saved_paths = manager.process_and_save(
        data_path=data_path,
        dataset_name="lung_embeddings",
        annotation_column='ann_finest_level',
        input_type='singlecell',
        pre_normalized='F',
        target_resolution='t5',
        batch_size=1000,
        save_formats=['hf', 'numpy', 'csv']
    )
    
    print("Embedding generation complete!")
    print("Saved files:")
    for format_name, path in saved_paths.items():
        print(f"  {format_name}: {path}")


if __name__ == "__main__":
    main()
