# scFoundation Module Configuration

# Path to scFoundation model checkpoint
# Download from: https://hopebio2020.sharepoint.com/:f:/s/PublicSharedfiles/EmUQnvZMETlDvoCaBduCNeIBQArcOrd8T8iEpiGofFZ9CQ
MODEL_CHECKPOINT_PATH = "models/models.ckpt"

# Path to gene list file (19,264 genes)
# This should be the OS_scRNA_gene_index.19264.tsv file from the scFoundation repository
GENE_LIST_PATH = "OS_scRNA_gene_index.19264.tsv"

# Default preprocessing parameters
DEFAULT_QC_MIN_GENES = 200
DEFAULT_QC_MIN_CELLS = 3

# Default inference parameters
DEFAULT_OUTPUT_TYPE = "cell"  # Options: "cell", "gene", "gene_batch"
DEFAULT_INPUT_TYPE = "singlecell"  # Options: "singlecell", "bulk"
DEFAULT_PRE_NORMALIZED = "F"  # Options: "F", "T", "A"
DEFAULT_TGT_HIGH_RES = "t4"  # Examples: "t4", "f2", "a1.5"
DEFAULT_POOL_TYPE = "all"  # Options: "all", "max"

# Compute settings
DEFAULT_DEVICE = "auto"  # Options: "auto", "cuda", "cpu"
DEFAULT_BATCH_SIZE = 1000  # For processing large datasets

# Output settings
DEFAULT_OUTPUT_DIR = "output/"
DEFAULT_FIGURE_DIR = "figures/"

# File format settings
SUPPORTED_INPUT_FORMATS = [".h5ad", ".csv", ".npy", ".npz"]
DEFAULT_OUTPUT_FORMAT = ".npy"

# Model-specific settings
SCFOUNDATION_GENE_COUNT = 19264
SCFOUNDATION_EXTENDED_COUNT = 19266  # With resolution tokens

# Memory and performance settings
MAX_CELLS_GENE_BATCH = 5
LARGE_DATASET_THRESHOLD = 10000  # cells
MEMORY_EFFICIENT_THRESHOLD = 50000  # cells
