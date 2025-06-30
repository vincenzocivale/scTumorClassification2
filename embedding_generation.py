# %%
# Import essential libraries
import scanpy as sc
import time
import numpy as np
import torch
import gc

from src.telegram import TelegramNotifier
from src.config_optimized import *

# Initialize Telegram notifier
notifier = TelegramNotifier(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)

def print_memory_usage():
    """Print current memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        print(f"  GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
    
    import psutil
    process = psutil.Process()
    ram_gb = process.memory_info().rss / 1024**3
    print(f"  RAM Usage: {ram_gb:.2f} GB")

def cleanup_memory():
    """Force cleanup of memory and cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# %%
print("Loading lung cell atlas dataset...")
print_memory_usage()

start_time = time.time()
adata = sc.read_h5ad(NERVOUS_DATASET_PATH)
load_time = time.time() - start_time

print(f"Loaded dataset with {adata.shape[0]:,} cells and {adata.shape[1]:,} genes")
print(f"Data loading time: {load_time:.2f} seconds")
print_memory_usage()

if adata.raw is not None:
    print(f"Raw data shape: {adata.raw.shape}")
    print("Using raw data for embedding generation")

# %%
# Generate embeddings using optimized scFoundation workflow
from src.optimized_dataset_manager_fixed import OptimizedEmbeddingDatasetManager

notifier.send_message(f"Lung dataset loaded ({adata.shape[0]:,} cells). Starting optimized embedding generation...")

# Configuration
output_dir = f"{OUTPUT_BASE_DIR}/nervous_system"

print(f"Initializing optimized embedding generation...")
print(f"  Model: {MODEL_PATH}")
print(f"  Gene list: {GENE_LIST_PATH}")
print(f"  Output: {output_dir}")
print(f"  Inference batch size: {INFERENCE_BATCH_SIZE}")
print(f"  Data batch size: {DATA_BATCH_SIZE}")

# Initialize optimized dataset manager
manager = OptimizedEmbeddingDatasetManager(
    model_path=MODEL_PATH,
    gene_list_path=GENE_LIST_PATH,
    output_dir=output_dir,
    device=DEVICE,
    inference_batch_size=INFERENCE_BATCH_SIZE
)

# Process and save embeddings with optimized pipeline
print(f"\nStarting embedding generation at {time.strftime('%Y-%m-%d %H:%M:%S')}")
print_memory_usage()

embedding_start_time = time.time()

saved_paths = manager.process_and_save_optimized(
    data_path=adata,
    dataset_name="nervous_system_embeddings",
    annotation_column=ANNOTATION_COLUMN,
    input_type=INPUT_TYPE,
    pre_normalized=PRE_NORMALIZED,
    target_resolution=TARGET_RESOLUTION,
    data_batch_size=DATA_BATCH_SIZE,
    save_formats=SAVE_FORMATS
)

embedding_time = time.time() - embedding_start_time
processing_rate = adata.shape[0] / embedding_time

print(f"\n=== EMBEDDING GENERATION COMPLETED ===")
print(f"Total time: {embedding_time:.2f} seconds ({embedding_time/3600:.2f} hours)")
print(f"Processing rate: {processing_rate:.2f} cells/second")
print(f"Speedup vs original (~5 cells/sec): {processing_rate/5:.1f}x")
print(f"Saved to: {saved_paths}")
print_memory_usage()

# Final cleanup
cleanup_memory()
del adata  # Remove dataset from memory
print("\nFinal memory cleanup completed")
print_memory_usage()

# %%
# Validate results
print("\nValidating embedding results...")
try:
    if 'hf_dataset' in saved_paths:
        from datasets import Dataset
        dataset = Dataset.load_from_disk(saved_paths['hf_dataset'])
        
        print(f"✓ HuggingFace dataset loaded successfully")
        print(f"  Dataset size: {len(dataset):,} samples")
        print(f"  Features: {list(dataset.features.keys())}")
        
        # Check a sample embedding
        sample_embedding = np.array(dataset[0]['embeddings'])
        print(f"  Embedding dimension: {len(sample_embedding)}")
        print(f"  Embedding range: [{sample_embedding.min():.4f}, {sample_embedding.max():.4f}]")
        print(f"  Non-zero values: {np.count_nonzero(sample_embedding)}/{len(sample_embedding)}")
        
        # Check annotations
        unique_annotations = set(dataset['annotations'])
        print(f"  Unique cell types: {len(unique_annotations)}")
        
except Exception as e:
    print(f"✗ Validation failed: {e}")


# Send completion notification
notifier.send_message(
    f"✅ Optimized lung embedding completed!\n"
    f"📊 Processed: {adata.shape[0]:,} cells\n"
    f"⏱️ Time: {embedding_time/3600:.2f} hours\n"
    f"🚀 Rate: {processing_rate:.1f} cells/sec\n"
    f"📈 Speedup: {processing_rate/5:.1f}x vs original"
)


