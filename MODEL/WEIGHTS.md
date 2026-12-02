# Pretrained weights: what was removed locally and how to restore it

On 2026-12-02 the large downloaded foundation-model weights were deleted from this machine. They were never uploaded to S3. All scripts that load them are unchanged, and the sha256 of every deleted file is in `weights_sha256.txt`.

| Model | Used by | Expected path or cache | Source | Size |
|---|---|---|---|---|
| OmniBinder-XL (`omnibinder-XL.pt`) | `MODEL/OMNI/common/omni_lib.py` (`WEIGHTS`) | `cml_work/work/omni_w/omnibinder-XL.pt` | Original download URL was not recorded. Obtain the file from the OmniBinder authors and check the sha256. | 4.3 GB |
| CORAL adapter `coral-epoch-9` | `MODEL/CORAL/common/coral_lib.py` (`ADAPTER`) | `cml_work/work/coral_weights/coral-epoch-9/` | CORAL repository `https://github.com/MarioCatalano99/Coral.git` and its released adapter. Original download URL was not recorded. | 388 MB |
| DNABERT-2-117M (CORAL RNA encoder) | `coral_lib.py` (`RNA_DIR`) | `cml_work/work/dnabert2_w/` | Hugging Face `zhihan1996/DNABERT-2-117M` | 447 MB |
| ESM-2 150M | `coral_lib.py` (`PROT_ENC`), OmniBinder protein branch | Hugging Face cache | Hugging Face `facebook/esm2_t30_150M_UR50D` | 568 MB |
| ESM-2 650M | Fatima's experiment | Hugging Face cache | Hugging Face `facebook/esm2_t33_650M_UR50D` | 2.5 GB |

`COMMON/download_weights.sh` restores the three that have a public source and prints what must be placed by hand for the other two. Then verify with `sha256sum -c weights_sha256.txt` run from `/`.

Not removed: trained checkpoints we produced (locked GNN checkpoints under `MODEL/GNN/`), derived embedding caches such as `MODEL/OMNI/cache/`, predictions and all results. The cached embeddings mean most Omni and CORAL results can be inspected without the weights; re-running them needs the weights.

Licences of these pretrained weights: see [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md) (ESM-2 MIT, DNABERT-2 Apache-2.0, CORAL Apache-2.0; OmniBinder-XL not documented).
