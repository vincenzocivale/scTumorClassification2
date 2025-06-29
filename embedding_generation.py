# %%
# Import essential libraries
import scanpy as sc

# %%
adata = sc.read_h5ad('datasets/lung_cell_atlas.h5ad')

if adata.raw is not None:
    print(f"Raw data shape: {adata.raw.shape}")

# %% [markdown]
# Sono presenti i dati raw

# %%
# Generate embeddings for the full dataset using scFoundation
from src.dataset_manager import EmbeddingDatasetManager

# Configuration
model_path = "model/scFoundation/models1.ckpt"
gene_list_path = "model/scFoundation/OS_scRNA_gene_index.19264.tsv"
output_dir = "datasets/interim/lung"

# Initialize dataset manager
manager = EmbeddingDatasetManager(
    model_path=model_path,
    gene_list_path=gene_list_path,
    output_dir=output_dir,
    device='cuda'
)

# Process and save embeddings directly from h5ad file
saved_paths = manager.process_and_save(
    data_path=adata,
    dataset_name="lung_embeddings",
    annotation_column='ann_finest_level',
    input_type='singlecell',
    pre_normalized='F',
    target_resolution='t5',
    batch_size=10000,
    save_formats=['hf']
)

print("\nEmbedding generation complete!")
for format_name, path in saved_paths.items():
    print(f"{format_name}: {path}")


