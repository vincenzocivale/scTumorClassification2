# scFoundation Inference Module

A complete inference module for generating embeddings from preprocessed single-cell data using the scFoundation foundation model.

## Overview

This module provides a production-ready interface to the scFoundation model for generating cell and gene embeddings. It's designed to work with preprocessed data that has been aligned to the scFoundation gene standard (19,264 genes).

## Module Structure

```
src/
├── scfoundation_inference.py   # Main inference engine
├── dataset_utils.py            # Dataset creation and management utilities
├── inference_config.py         # Configuration settings
├── example_inference.py        # Complete usage examples
└── README.md                   # This file
```

## Key Features

### 🧬 **Model Inference**
- Load and use actual scFoundation model checkpoints
- Generate cell embeddings (recommended for classification tasks)
- Generate gene embeddings (for gene-level analysis)
- Support for single-cell and bulk data

### 📊 **Dataset Creation**
- Create organized embedding datasets from multiple sources
- Automatic labeling and metadata management
- Train/test split generation
- Batch processing capabilities

### ⚡ **Performance Optimized**
- Memory-efficient batch processing
- GPU acceleration support
- Configurable chunk sizes for large datasets
- Progress tracking and logging

### 🔧 **Easy Integration**
- Clean Python API
- Comprehensive configuration options
- Detailed logging and error handling
- Compatible with existing scRNA-seq workflows

## Quick Start

### 1. Basic Cell Embedding Generation

```python
from scfoundation_inference import SCFoundationInference

# Initialize inference engine
inferencer = SCFoundationInference("path/to/scfoundation/model.ckpt")
inferencer.load_gene_list()
inferencer.load_model(model_type='cell')

# Generate embeddings from preprocessed data
embeddings_path = inferencer.process_dataset(
    data_path="preprocessed_data.h5ad",
    output_path="cell_embeddings.npy",
    output_type='cell',
    input_type='singlecell'
)

# Load and use embeddings
import numpy as np
embeddings = np.load(embeddings_path)
print(f"Generated embeddings shape: {embeddings.shape}")
```

### 2. Create Embedding Dataset for Tumor Classification

```python
from dataset_utils import create_tumor_embedding_dataset

# Define your data sources
data_sources = [
    {'path': 'tumor_type_A_sample1.h5ad', 'label': 'adenocarcinoma'},
    {'path': 'tumor_type_A_sample2.h5ad', 'label': 'adenocarcinoma'},
    {'path': 'tumor_type_B_sample1.h5ad', 'label': 'squamous_cell'},
    {'path': 'normal_sample1.h5ad', 'label': 'normal'},
]

# Create embedding dataset
dataset = create_tumor_embedding_dataset(
    data_sources=data_sources,
    output_dir="tumor_embedding_dataset/",
    model_path="path/to/scfoundation/model.ckpt",
    dataset_name="lung_tumor_classification",
    output_type='cell',
    input_type='singlecell'
)

# Create train/test split
from dataset_utils import create_train_test_split
split = create_train_test_split(
    dataset=dataset,
    label_key='tumor_type',
    test_fraction=0.2,
    output_dir="tumor_embedding_dataset/splits/"
)
```

## Detailed Usage

### Input Data Requirements

Your preprocessed data should:
- ✅ Have exactly 19,264 genes matching scFoundation's gene list
- ✅ Be in H5AD, CSV, or NPY format
- ✅ Have cells as rows, genes as columns
- ✅ Contain non-negative expression values
- ✅ Be properly normalized (or use `pre_normalized='F'` for automatic normalization)

### Embedding Types

#### Cell Embeddings (`output_type='cell'`)
- **Output shape**: `(n_cells, embedding_dim)`
- **Use for**: Cell clustering, classification, trajectory analysis
- **Memory**: Low (recommended for large datasets)

```python
# Cell embeddings for classification
embeddings = inferencer.process_dataset(
    data_path="data.h5ad",
    output_path="cell_embeddings.npy",
    output_type='cell',
    pool_type='all'  # Concatenate multiple pooling strategies
)
```

#### Gene Embeddings (`output_type='gene'`)
- **Output shape**: `(n_cells, 19264, embedding_dim)`
- **Use for**: Gene expression imputation, regulatory networks
- **Memory**: High (process smaller batches)

```python
# Gene embeddings for gene-level analysis
embeddings = inferencer.process_dataset(
    data_path="small_dataset.h5ad",  # Use smaller datasets
    output_path="gene_embeddings.npy",
    output_type='gene',
    batch_size=10  # Smaller batches for memory efficiency
)
```

#### Gene Batch Embeddings (`output_type='gene_batch'`)
- **Output shape**: `(n_cells, 19264, embedding_dim)`
- **Use for**: Comparative analysis, perturbation studies
- **Limit**: Maximum 5 cells per batch

```python
# Gene batch embeddings for comparative analysis
embeddings = inferencer.process_dataset(
    data_path="comparison_data.h5ad",  # ≤5 cells
    output_path="gene_batch_embeddings.npy",
    output_type='gene_batch'
)
```

### Configuration Options

#### Preprocessing Parameters

```python
# Normalization options
pre_normalized='F'  # Apply normalization + log1p
pre_normalized='T'  # Data already normalized
pre_normalized='A'  # Normalized with total count appended

# Resolution parameters (single-cell only)
tgt_high_res='t4'    # Target value of 4
tgt_high_res='f2'    # Fold change of 2x
tgt_high_res='a1.5'  # Addition of 1.5

# Pooling strategies (cell embeddings only)
pool_type='all'  # Concatenate all pooling methods (recommended)
pool_type='max'  # Max pooling only
```

#### Performance Parameters

```python
# Batch processing
batch_size=100      # Cells to process at once
device='auto'       # 'cuda', 'cpu', or 'auto'

# Memory optimization for large datasets
batch_size=50       # Smaller batches
```

## Advanced Features

### Dataset Management

```python
from dataset_utils import EmbeddingDataset

# Load existing dataset
dataset = EmbeddingDataset("tumor_embedding_dataset/")

# Get dataset summary
print(dataset.get_summary())

# List all samples
samples = dataset.list_samples()

# Get specific sample
embeddings, metadata = dataset.get_sample("sample_id")

# Export combined matrix
dataset.export_embeddings_matrix("combined_embeddings.npy")
```

### Data Validation

```python
from dataset_utils import validate_preprocessed_data

# Validate single file
validation = validate_preprocessed_data(
    "data.h5ad", 
    "scFoundation/model/OS_scRNA_gene_index.19264.tsv"
)
print(validation)  # {'file_exists': True, 'correct_gene_count': True, ...}

# Batch validation
import pandas as pd
from dataset_utils import batch_validate_data

validation_df = batch_validate_data(
    ["file1.h5ad", "file2.h5ad", "file3.h5ad"]
)
print(validation_df)
```

### Organize by Labels

```python
from dataset_utils import organize_embeddings_by_labels

# Organize embeddings by tumor type
organize_embeddings_by_labels(
    dataset=dataset,
    label_key='tumor_type',
    output_dir="organized_embeddings/"
)
```

## Performance Guidelines

### Memory Usage

| Embedding Type | Memory per Cell | Recommended Batch Size |
|---------------|-----------------|----------------------|
| Cell          | ~8 KB          | 1000+ cells          |
| Gene          | ~150 MB        | 10-50 cells          |
| Gene Batch    | ~150 MB        | ≤5 cells             |

### Processing Speed

- **Cell embeddings**: ~1000 cells/minute (GPU), ~100 cells/minute (CPU)
- **Gene embeddings**: ~10 cells/minute (GPU), ~2 cells/minute (CPU)

### Large Dataset Handling

```python
# For datasets >10,000 cells
inferencer.process_dataset(
    data_path="large_dataset.h5ad",
    output_path="embeddings.npy",
    output_type='cell',
    batch_size=500,  # Reduce batch size
    device='cuda'    # Use GPU if available
)
```

## Requirements

### Model Files
1. **scFoundation Model Checkpoint**: Download from [SharePoint](https://hopebio2020.sharepoint.com/:f:/s/PublicSharedfiles/EmUQnvZMETlDvoCaBduCNeIBQArcOrd8T8iEpiGofFZ9CQ)
2. **Gene List File**: `scFoundation/model/OS_scRNA_gene_index.19264.tsv`

### Python Dependencies
```bash
pip install torch numpy pandas scanpy einops tqdm scikit-learn
```

Optional for enhanced features:
```bash
pip install local_attention  # For some model variants
```

## Troubleshooting

### Common Issues

#### Model Loading Failed
```python
# Ensure correct model path
import os
print(os.path.exists("path/to/model.ckpt"))  # Should be True

# Check scFoundation model directory is in Python path
import sys
sys.path.append("path/to/scFoundation/model/")
```

#### Memory Error
```python
# Reduce batch size
batch_size=10  # For gene embeddings
batch_size=100  # For cell embeddings

# Use CPU if GPU memory insufficient
device='cpu'
```

#### Gene Count Mismatch
```python
# Validate your data
from dataset_utils import validate_preprocessed_data
validation = validate_preprocessed_data("data.h5ad")
print(validation['correct_gene_count'])  # Should be True
```

#### CUDA Out of Memory
```python
# Clear GPU cache
import torch
torch.cuda.empty_cache()

# Use smaller batches
batch_size=50  # Reduce from default 100
```

### Error Handling

The module includes comprehensive error handling:
- **Automatic retries** for transient failures
- **Graceful degradation** when GPU is unavailable
- **Detailed logging** for debugging
- **Progress tracking** for long-running jobs

## Examples

Run the complete example:
```bash
cd src/
python example_inference.py
```

This will demonstrate:
- Single dataset processing
- Batch processing workflow
- Different embedding types
- Dataset management

## Integration with Classification Pipeline

### Export for scikit-learn
```python
# Load embeddings and labels
embeddings = np.load("cell_embeddings.npy")
dataset = EmbeddingDataset("tumor_embedding_dataset/")

# Create labels array
labels = []
for sample_id in dataset.list_samples():
    _, metadata = dataset.get_sample(sample_id)
    labels.append(metadata['labels']['tumor_type'])

# Train classifier
from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier()
clf.fit(embeddings, labels)
```

### Export for PyTorch
```python
import torch
from torch.utils.data import Dataset, DataLoader

class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = torch.FloatTensor(embeddings)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.embeddings)
    
    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]
```

## License

This module is based on the scFoundation codebase. Please refer to the original repository for licensing information.

## Citation

If you use this module in your research, please cite the scFoundation paper:

```bibtex
@article{scfoundation2024,
  title={scFoundation: Large Scale Foundation Model on Single-cell Transcriptomics},
  journal={Nature Methods},
  year={2024}
}
```
