# Third-party components and data

Everything under `src/` and `scripts/` is original work for this hackathon. The frame-averaging transformer follows the *idea* of FAFormer
(frame averaging + invariant pair bias for protein-RNA contact prediction) but contains no code or weights from its authors.

| component | use | licence |
|---|---|---|
| ESM-2 650M (Meta FAIR) | frozen protein language-model embeddings, input to the contact model | MIT |
| RhoFold+ (ml4bio) | single-sequence 3D models of the 9,850 hairpins and their internal embeddings, no MSA | Apache-2.0 |
| ViennaRNA | MFE folds, base-pair probabilities, free energies | ViennaRNA licence (free for academic use) |
| mmseqs2 | 30%-identity clustering of PDB chains; search for coat-protein homologs | GPL-3.0 (external tool, not redistributed) |
| gemmi | structure parsing | MPL-2.0 |
| RCSB Protein Data Bank | 1,761 public protein-RNA entries (X-ray/EM, <= 3.5 A) used for pretraining; PP7 2QUX, MS2 1ZDI, Q-beta 4L8H coat-protein dimers | CC0 |
| GNRPA core | nested rollout policy adaptation, copied and simplified from the author's own earlier project (`montparnasse`), see `src/a51ood/gnrpa.py` | author's own code |
| Hackathon data (rscore library, RBP table) | **not redistributed in this folder** (`data/` is git-ignored); place the organisers' files as described in the README | organisers' terms |
