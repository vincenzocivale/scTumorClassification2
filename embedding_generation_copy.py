# %%
# Import essential libraries
import scanpy as sc

from src.telegram import TelegramNotifier

# Notify completion via Telegram
bot_token = "8145248176:AAHjCprIvnz7AB4-oS8ycvdNlRBw519z-rg"
chat_id = "564539816"  

notifier = TelegramNotifier(bot_token, chat_id)

# %%
adata = sc.read_h5ad('/data2/home/vcivale/scTumorClassification/datasets/nervous_system_cell_atlas.h5ad')

if adata.raw is not None:
    print(f"Raw data shape: {adata.raw.shape}")

# %% [markdown]
# Sono presenti i dati raw

# %%
# Generate embeddings for the full dataset using scFoundation
from src.dataset_manager import EmbeddingDatasetManager

notifier.send_message("Anndata Nervous loaded successfully, starting embedding generation...")

# Configuration
model_path = "/data2/home/vcivale/scTumorClassification/model/scFoundation/models1.ckpt"
gene_list_path = "/data2/home/vcivale/scTumorClassification/model/scFoundation/OS_scRNA_gene_index.19264.tsv"
output_dir = "/data2/home/vcivale/scTumorClassification/datasets/interim/nervous_system"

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
    dataset_name="nervous_system_embeddings",
    annotation_column='ann_finest_level',
    input_type='singlecell',
    pre_normalized='F',
    target_resolution='t5',
    batch_size=10000,
    save_formats=['hf']
)

# Quando vuoi inviare un messaggio
notifier.send_message("Embedding of nervous system dataset completed successfully!")


