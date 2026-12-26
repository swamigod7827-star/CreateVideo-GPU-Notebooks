# CreateVideo GPU Notebooks

Cleanly separated GPU notebooks & scripts for **Create Video Studio OS** across Google Colab, Kaggle GPU, Lightning AI, and Hugging Face ZeroGPU.

## Folder Structure

### `audio-studio/` (47 voice & audio engines × 4 platforms = 188 files)
Used by **Audio Studio → Voice Vault**.
- `audio-studio/colab/` — 47 `.ipynb` notebooks
- `audio-studio/kaggle/` — 47 `.ipynb` notebooks
- `audio-studio/lightning/` — 47 `.py` scripts
- `audio-studio/hf/` — 47 `.py` scripts

### `gpu-hub/` (46 open-source HF models + 1 universal server × 4 platforms = 188 files)
Used by **Universal GPU Hub** (Image · Video · LLM).
- `gpu-hub/colab/` — 47 `.ipynb` notebooks (`universal_colab_gpu.ipynb` + 46 collision-free `owner_model` notebooks)
- `gpu-hub/kaggle/` — 47 `.ipynb` notebooks
- `gpu-hub/lightning/` — 47 `.py` scripts
- `gpu-hub/hf/` — 47 `.py` scripts
