<div align="center">

# 📜 Third-party licenses
### Data, structures, pretrained models and software used in this project

</div>

⬅️ [Main README](README.md) · [Project license (MIT)](LICENSE)

Our own code and trained GNN weights are under the [MIT License](LICENSE). Everything below belongs to its authors and keeps its own license.

---

## 📊 Data

| what | where in this repo | source | license |
|---|---|---|---|
| A51 hackathon dataset (`interactions.csv`, `RBPs.csv`) | [`rawdata/`](rawdata/) | Katz, N. *et al.* *Nature Communications* **12**, 1576 (2021); raw reads SRA `SRP301887`; Zenodo `10.5281/zenodo.4421793` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Train / val / test splits derived from that dataset | [`Splitdata/`](Splitdata/) | made by us from the dataset above (adapted material) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with attribution to Katz *et al.* |
| External MS2 hairpin affinity table (129,248 variants) | [`MODEL/TRANSFER_LEARNING/data/ms2_ext.csv`](MODEL/TRANSFER_LEARNING/data/ms2_ext.csv) | derived from Supplementary Table S2 of Buenrostro, J. D. *et al.* *Nature Biotechnology* **32**, 562 (2014), doi `10.1038/nbt.2880` | publicly available supplementary data; no open license is stated, so the publisher's terms apply. Cite the paper when reusing. |
| Crystal structures PP7 `2QUX`, MS2 `1ZDI`, Qβ `4L8H` | inside [`Splitdata/share_template_features.zip`](Splitdata/share_template_features.zip) | [RCSB Protein Data Bank](https://www.rcsb.org/) | [CC0 1.0](https://www.wwpdb.org/about/usage-policies) (wwPDB usage policy) |

## 🤖 Pretrained models we used

The weights are **not** included in this repository (see [`MODEL/WEIGHTS.md`](MODEL/WEIGHTS.md) for how to restore them).

| model | used for | source | license |
|---|---|---|---|
| ESM-2 150M (`facebook/esm2_t30_150M_UR50D`) | protein encoder inside CORAL; OmniBinder protein branch | [Hugging Face](https://huggingface.co/facebook/esm2_t30_150M_UR50D) · [GitHub](https://github.com/facebookresearch/esm) | MIT |
| ESM-2 650M (`facebook/esm2_t33_650M_UR50D`) | protein embeddings in one experiment | [Hugging Face](https://huggingface.co/facebook/esm2_t33_650M_UR50D) | MIT |
| DNABERT-2 117M (`zhihan1996/DNABERT-2-117M`) | RNA encoder inside CORAL | [Hugging Face](https://huggingface.co/zhihan1996/DNABERT-2-117M) · [GitHub](https://github.com/MAGICS-LAB/DNABERT_2) | Apache-2.0 (GitHub repository license; the Hugging Face card states none) |
| CORAL (code and adapter `coral-epoch-9`) | pretrained RNA–protein model, frozen and adapted | [GitHub](https://github.com/MarioCatalano99/Coral) | Apache-2.0 |
| OmniBinder-XL (`omnibinder-XL.pt`) | pretrained RNA–protein model, frozen and adapted | obtained from the OmniBinder authors; download URL not recorded | ⚠️ **not documented.** Check the terms with the OmniBinder authors before redistributing anything derived from it. |

## 🛠️ Software

| software | used for | license |
|---|---|---|
| [ViennaRNA Package](https://github.com/ViennaRNA/ViennaRNA) | folding features (`MODEL/TRANSFER_LEARNING/data/vienna_*.csv`, GNN_v3 soft pairs) | own license: free for research, educational and commercial use and modification, provided it is not redistributed for a fee and the authors and the Institute for Theoretical Chemistry, University of Vienna, are credited |
| PyTorch | all neural models | BSD-3-Clause |
| Hugging Face Transformers · PEFT | loading pretrained models · LoRA | Apache-2.0 |
| scikit-learn | classical models, metrics | BSD-3-Clause |
| LightGBM | gradient boosting | MIT |
| XGBoost · CatBoost | gradient boosting | Apache-2.0 |
| SHAP | tree interpretability | MIT |
| NumPy · pandas · SciPy | data handling | BSD-3-Clause |
| Matplotlib | figures | Matplotlib license (PSF-based) |
| RapidFuzz | edit distances for the splits | MIT |
| gemmi | reading crystal structures (template features script) | MPL-2.0 |

These libraries are not redistributed here; they are installed separately (versions in [`code/splitting/requirements.lock.txt`](code/splitting/requirements.lock.txt)).

---

<sub>License information was checked against each project's repository or model card in December 2026. It is provided for convenience and is not legal advice; check the source before commercial use.</sub>
