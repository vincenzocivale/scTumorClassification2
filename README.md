# scFoundation Module

A clean and concise Python module for preprocessing single-cell RNA-seq data and performing inference with the scFoundation foundation model.

## Overview

This module provides two main classes:

1. **SCFoundationProcessor**: For preprocessing single-cell RNA-seq data to match scFoundation requirements
2. **SCFoundationInference**: For performing inference with the scFoundation model to generate cell and gene embeddings

## Features

### Data Preprocessing
- Gene symbol alignment to scFoundation's 19,264 gene standard
- Quality control filtering (cells and genes)
- Multiple input format support (10x, CSV, H5AD)
- Automatic data normalization and log transformation
- QC metrics calculation and visualization

### Model Inference
- Cell embedding generation
- Gene embedding generation (individual and batch mode)
- Support for both single-cell and bulk data
- Flexible preprocessing options
- Batch processing capabilities

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have the scFoundation model files:
   - Model checkpoint (`.ckpt` file)
   - Gene list file (`OS_scRNA_gene_index.19264.tsv`)

## Quick Start

### Basic Preprocessing

```python
from sc_foundation import SCFoundationProcessor

# Initialize processor with gene list
processor = SCFoundationProcessor(gene_list_path="OS_scRNA_gene_index.19264.tsv")

# Process data (all-in-one)
processed_data = processor.preprocess_data(
    data_path="your_data.h5ad",  # or .csv, or 10x directory
    save_path="processed_data.h5ad",
    qc_min_genes=200,
    qc_min_cells=3
)
```

### Basic Inference

```python
from sc_foundation import SCFoundationInference

# Initialize inference engine
inferencer = SCFoundationInference(model_path="path/to/model.ckpt")

# Generate cell embeddings
embeddings = inferencer.get_embeddings(
    data_path="processed_data.h5ad",
    output_type="cell",
    input_type="singlecell"
)
```

## Detailed Usage

### Step-by-Step Preprocessing

```python
from sc_foundation import SCFoundationProcessor
import scanpy as sc
import pandas as pd

# Initialize processor
processor = SCFoundationProcessor(gene_list_path="OS_scRNA_gene_index.19264.tsv")

# Load your data
adata = sc.read_h5ad("your_data.h5ad")

# Convert to DataFrame for gene alignment
X_df = pd.DataFrame(adata.X.toarray(), 
                   index=adata.obs_names, 
                   columns=adata.var_names)

# Align genes to scFoundation standard
X_aligned, missing_genes, var_info = processor.main_gene_selection(X_df, processor.gene_list)

# Create new AnnData with aligned genes
adata_aligned = sc.AnnData(X_aligned)
adata_aligned.obs = adata.obs

# Apply quality control
adata_filtered = processor.basic_filter(adata_aligned, qc_min_genes=200, qc_min_cells=3)
adata_qc = processor.qc_metrics_info(adata_filtered)

# Save processed data
processor.save_adata_h5ad(adata_qc, "processed_data.h5ad")
```

### Advanced Inference Options

```python
from sc_foundation import SCFoundationInference

# Initialize with specific device
inferencer = SCFoundationInference(model_path="model.ckpt", device="cuda")

# Load appropriate model type
inferencer.load_model(model_type="cell")  # or "gene" for gene embeddings

# Single-cell data with custom parameters
cell_embeddings = inferencer.get_embeddings(
    data_path="data.csv",
    output_type="cell",
    input_type="singlecell",
    pre_normalized="F",      # Not pre-normalized
    tgt_high_res="t4",       # Target high resolution
    pool_type="all"          # Pooling strategy
)

# Gene embeddings (individual processing)
gene_embeddings = inferencer.get_embeddings(
    data_path="data.csv",
    output_type="gene",
    input_type="singlecell"
)

# Gene embeddings (batch processing, max 5 cells)
gene_batch_embeddings = inferencer.get_embeddings(
    data_path="small_data.csv",  # ≤5 cells
    output_type="gene_batch",
    input_type="singlecell"
)

# Bulk data processing
bulk_embeddings = inferencer.get_embeddings(
    data_path="bulk_data.csv",
    output_type="cell",
    input_type="bulk",
    pre_normalized="F"
)
```

## Parameters

### Preprocessing Parameters

- **qc_min_genes**: Minimum genes per cell (default: 200)
- **qc_min_cells**: Minimum cells per gene (default: 0)
- **plot_show**: Whether to display QC plots (default: False)

### Inference Parameters

- **output_type**: Type of embeddings to generate
  - `"cell"`: Cell embeddings (N×hidden_dim)
  - `"gene"`: Gene embeddings processed individually (N×19264×hidden_dim)
  - `"gene_batch"`: Gene embeddings processed as batch (≤5 cells)

- **input_type**: Type of input data
  - `"singlecell"`: Single-cell RNA-seq data
  - `"bulk"`: Bulk RNA-seq data

- **pre_normalized**: Normalization status of input data
  - `"F"`: Not normalized (will apply normalization)
  - `"T"`: Already normalized
  - `"A"`: Normalized with total count appended

- **tgt_high_res**: Target high resolution parameter (single-cell only)
  - `"t4"`: Target value of 4
  - `"f2"`: Fold change of 2
  - `"a1.5"`: Addition of 1.5

- **pool_type**: Pooling strategy for cell embeddings
  - `"all"`: Concatenate all pooling methods
  - `"max"`: Max pooling only

## Input Data Formats

### Supported File Types
- **H5AD**: AnnData format (`.h5ad`)
- **CSV**: Comma-separated values (`.csv`)
- **10x**: 10x Genomics directory format
- **NPY**: NumPy array format (`.npy`)

### Data Requirements
- Genes should be in columns, cells in rows (for CSV/NPY)
- Gene names should match or be convertible to scFoundation's gene list
- For scFoundation inference, data must have exactly 19,264 genes

## Output Formats

### Cell Embeddings
- Shape: (n_cells, embedding_dim)
- Saved as NumPy array (`.npy`)

### Gene Embeddings
- Individual mode: (n_cells, 19264, embedding_dim)
- Batch mode: (n_cells, 19264, embedding_dim)
- Saved as NumPy array (`.npy`)

## Example Workflow

```python
# Complete workflow example
from sc_foundation import SCFoundationProcessor, SCFoundationInference

# 1. Preprocessing
processor = SCFoundationProcessor("OS_scRNA_gene_index.19264.tsv")
processed_data = processor.preprocess_data(
    data_path="raw_data.h5ad",
    save_path="processed_data.h5ad"
)

# 2. Inference
inferencer = SCFoundationInference("scfoundation_model.ckpt")
cell_embeddings = inferencer.get_embeddings(
    data_path="processed_data.h5ad",
    output_type="cell",
    input_type="singlecell"
)

# 3. Use embeddings for downstream analysis
print(f"Generated embeddings shape: {cell_embeddings.shape}")
# Continue with clustering, classification, etc.
```

## Important Notes

1. **Model Files**: You need to obtain the scFoundation model checkpoint and gene list file from the official repository.

2. **Gene Alignment**: The module automatically aligns your genes to the scFoundation standard, padding missing genes with zeros.

3. **Memory Usage**: Gene embeddings require significantly more memory than cell embeddings.

4. **Batch Size**: For gene batch mode, maximum 5 cells are supported.

5. **Reproducibility**: Random seeds are set automatically for reproducible results.

## Requirements

- Python ≥ 3.8
- PyTorch ≥ 1.9.0
- scanpy ≥ 1.8.0
- pandas ≥ 1.3.0
- numpy ≥ 1.21.0
- scipy ≥ 1.7.0

See `requirements.txt` for complete list.

## Running the Example

```bash
python example_usage.py
```

This will create synthetic data and demonstrate all major functionality of the module.

## Troubleshooting

### Common Issues

1. **Gene List Not Found**: Ensure you have the `OS_scRNA_gene_index.19264.tsv` file
2. **Model Loading Failed**: Check that you have the correct model checkpoint file
3. **Memory Error**: Reduce batch size or use cell embeddings instead of gene embeddings
4. **CUDA Error**: Set device to "cpu" if GPU is not available

### Getting Help

For issues specific to the scFoundation model itself, refer to the original repository. For issues with this module, check that:
- All dependencies are installed
- Input data format is correct
- Model files are properly configured

## License

This module is based on the scFoundation codebase. Please refer to the original repository for licensing information.

## Citation

If you use this module in your research, please cite the original scFoundation paper:

```
@article{scfoundation2024,
  title={scFoundation: Large Scale Foundation Model on Single-cell Transcriptomics},
  journal={Nature Methods},
  year={2024}
}
```
