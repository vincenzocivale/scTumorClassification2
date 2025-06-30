"""
Configuration for optimized embedding generation
"""

# Model configuration
MODEL_PATH = "/data2/home/vcivale/scTumorClassification/model/scFoundation/models1.ckpt"
GENE_LIST_PATH = "/data2/home/vcivale/scTumorClassification/model/scFoundation/OS_scRNA_gene_index.19264.tsv"

# Data paths
LUNG_DATASET_PATH = "/data2/home/vcivale/scTumorClassification/datasets/lung_cell_atlas.h5ad"
NERVOUS_DATASET_PATH = "/data2/home/vcivale/scTumorClassification/datasets/nervous_system_cell_atlas.h5ad"
OUTPUT_BASE_DIR = "/data2/home/vcivale/scTumorClassification/datasets/interim"

# Processing parameters
# TRUE batch processing settings - now with real batching!
INFERENCE_BATCH_SIZE = 64  # Increased because now we do TRUE batch processing
DATA_BATCH_SIZE = 5000      # Keep moderate to save memory
DEVICE = 'cuda'

# Telegram notifications
TELEGRAM_BOT_TOKEN = "8145248176:AAHjCprIvnz7AB4-oS8ycvdNlRBw519z-rg"
TELEGRAM_CHAT_ID = "564539816"

# Processing settings
ANNOTATION_COLUMN = 'ann_finest_level'
INPUT_TYPE = 'singlecell'
PRE_NORMALIZED = 'F'
TARGET_RESOLUTION = 't5'
SAVE_FORMATS = ['hf']

# Performance tuning notes:
# - INFERENCE_BATCH_SIZE: Start with 64-128, increase if memory allows
# - DATA_BATCH_SIZE: Reduce if experiencing RAM issues
# - Monitor memory usage with monitor_memory.py script
# - If VRAM issues persist, further reduce INFERENCE_BATCH_SIZE to 64 or 32
# - INFERENCE_BATCH_SIZE: Start with 128-256, increase until GPU memory limit
# - DATA_BATCH_SIZE: Can be large (10K-50K) depending on system RAM
# - For very large datasets, consider reducing DATA_BATCH_SIZE if memory issues occur
