# The locked GNN (`sage_big_rg_scal`): a complete technical description

Scope: the locked "naive" v1 recipe, a GraphSAGE network on the RNA graph with a per-protein rank-gauss target. Everything here was read from the code (`MODEL/GNN/configs.py`, `core.py`, `models_gnn.py`, `MODEL/COMMON/data.py`, `metrics.py`) and checked by instantiating the real model on CPU and loading the real checkpoint `ensemble_diversity/sage_big_rg_scal/B_seed42/best.pt` (script `architecture_figures/verify_model.py`, raw output `architecture_figures/verify_results.json`). Nothing was trained. Only train rows were used for the worked example; no validation or test label or prediction was read or computed. Every performance number is marked VAL (validation) or TEST. Where an older document disagrees with the code, the code wins and the disagreement is listed in the errata (section 15).

![Architecture](architecture_figures/gnn_architecture_detailed.png)

*Figure 1. Data flow with tensor shapes (SVG: `architecture_figures/gnn_architecture_detailed.svg`).*

Notation: $B$ is the batch size, $L=27$ the padded length, $d=128$ the hidden size, $n$ the number of real nucleotides of one RNA (here 19), $m_i\in\{0,1\}$ the mask (1 for a real nucleotide).

---

## 1. Problem and data

**Task.** Given an RNA aptamer, its predicted secondary structure and a coat protein, predict a scalar binding-related score, `rscore`, for that RNA-protein pair. The score is a reporter-assay readout; larger is better binding. The metric that matters is how well the model ranks RNAs within each protein (macro Spearman, section 10).

**One row** of `rawdata/interactions.csv` is one measurement of one RNA against one protein (25,063 rows). The columns the model uses:

| column | meaning | where it enters |
|---|---|---|
| `aptamer_rna` | RNA sequence over A, C, G, U, 14 to 27 nt | node letters (section 3) |
| `structure` | dot-bracket string, same length, only `.`, `(`, `)` | base-pair edges (section 4); the symbols themselves are not fed to the network |
| `rbp` | PP7, MS2 or Qb | protein id (0, 1, 2) at the head |
| `mfe` | minimum free energy of the predicted fold | row scalar 1 |
| `edit_dist_pp7`, `edit_dist_ms2`, `edit_dist_qb` | edit distance of the RNA to each protein's wild-type site | row scalars 2, 3, 4 |
| (derived) own-WT distance | the one of the three distances that belongs to this row's protein | row scalar 5 |
| `rscore` | target | see section 8 |

All other columns (`aptamer_id`, `variant_id`, `prefix`, `suffix`, `position`, `design_class`, `site_length`, `replicate_group`) are not model inputs (they are used by the split code).

**Sizes (verified).** 25,063 rows, 9,850 unique RNAs, 3 proteins (PP7 8,542 rows, MS2 8,526, Qb 7,995). Length min 14, max 27, so `MAXLEN` = 27 (`data.py` line 25). Split B (the primary protocol): train 16,148 rows (6,313 unique RNAs; PP7 5,508, MS2 5,494, Qb 5,146), validation 3,507 rows, test about 3,434 rows, the rest excluded as a buffer (Splitdata v1: val/test RNAs are at least 3 edits from every other partition).

**Padding and masks.** Every RNA is padded on the right to 27 positions. `seq` is an int tensor $(B,27)$ with 0 for padding and 1, 2, 3, 4 for A, C, G, U (`core.py` line 62: `NT_IDX[c] + 1`, with `NT = "ACGU"`). `mask` is a float tensor $(B,27)$ equal to 1 on the first $n$ positions. The nucleotide vocabulary therefore has 5 entries. (A 4-entry structure vocabulary `st` is also built but is unused by this recipe, because `struct_feat=False`.)

**Target and its heavy tail.** `rscore` ranges from -249.0 to +42.7 (mean -8.39, sd 23.47, median -0.86). The distribution is strongly skewed to the left. On split B train rows: skew -4.39 (PP7), -2.19 (MS2), -2.27 (Qb); excess kurtosis 25.0, 9.6, 5.4; share of rows below -50: 4.3%, 0.7%, 13.9%. Section 8 explains how the target is made well-behaved.

---

## 2. A complete worked example

I used `row_id` 4 of the training partition of split B: **the MS2 wild-type RNA tested against MS2** (`variant_id` `ms2_wt_1_d1_1`, `aptamer_id` `apt_1022e1e5c0`). It is a real hairpin with one bulge and one 4-nucleotide hairpin loop, and it is a strong binder, so it sits in the extreme upper tail of the MS2 training distribution.

| item | value |
|---|---|
| sequence (19 nt) | `ACAUGAGGAUUACCCAUGU` |
| dot-bracket | `(((((.((....)))))))` |
| protein | MS2, protein id 1 |
| rscore (original scale) | 36.014 |
| rank-gauss target $t$ | 3.090 (section 8) |

Index by index (0-based):

| i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nt | A | C | A | U | G | A | G | G | A | U | U | A | C | C | C | A | U | G | U |
| db | ( | ( | ( | ( | ( | . | ( | ( | . | . | . | . | ) | ) | ) | ) | ) | ) | ) |
| token | 1 | 2 | 1 | 4 | 3 | 1 | 3 | 3 | 1 | 4 | 4 | 1 | 2 | 2 | 2 | 1 | 4 | 3 | 4 |

Tokens at positions 19 to 26 are 0 (padding) and the mask is 0 there. Nucleotide 5 (A) is an unpaired **bulge** on the 5' strand between the pairs (4,14) and (6,13); nucleotides 8 to 11 (A U U A) form the **hairpin loop**.

**Paired positions** (stack parser, listed in the order the closing brackets are met): (7,12), (6,13), (4,14), (3,15), (2,16), (1,17), (0,18). That is G7-C12, G6-C13, G4-C14, U3-A15, A2-U16, C1-G17, A0-U18.

**Row scalars** (standardised with the mean and sd of the 16,148 train rows, sd with the unbiased estimator):

| scalar | raw | train mean | train sd | standardised |
|---|---|---|---|---|
| mfe | -4.7 | -6.176 | 2.259 | +0.653 |
| edit_dist_pp7 | 14 | 11.733 | 4.134 | +0.548 |
| edit_dist_ms2 | 0 | 10.622 | 3.831 | -2.772 |
| edit_dist_qb | 11 | 10.591 | 3.111 | +0.131 |
| own-WT distance (MS2) | 0 | 10.994 | 3.767 | -2.918 |

(The two zero distances say that this RNA is the MS2 wild type itself.)

**Adjacency matrices** (19 x 19 block; rows and columns 19 to 26 are all zero because they are padding). Symmetric.

Backbone $A_{bb}$ has ones at $(i,i+1)$ and $(i+1,i)$ for $i=0..17$, so it is the tridiagonal band (18 edges):

```
     0 1 2 3 4 5 6 7 8 9 ...      (1 where |i-j| = 1, 0 elsewhere)
 0   0 1 0 0 0 0 0 0 0 0
 1   1 0 1 0 0 0 0 0 0 0
 2   0 1 0 1 0 0 0 0 0 0
 ...
18   0 ... 0 1 0   (only column 17)
```

Base-pair $A_{bp}$ has ones only at these symmetric positions (7 edges, none for nodes 5, 8, 9, 10, 11):

```
(0,18) (1,17) (2,16) (3,15) (4,14) (6,13) (7,12)     and their transposes
```

The union $A=\min(A_{bb}+A_{bp},1)$ has degree vector (nodes 0 to 18) `[2,3,3,3,3,2,3,3,2,2,2,2,3,3,3,3,3,3,2]`: paired stem nodes have degree 3 (two backbone neighbours and one partner), end nodes of the strand, the bulge and the loop nodes have degree 2.

Stages with actual shapes and a few values (batch of this one row; in training B is 128, so the leading 1 becomes 128):

| stage | shape | example numbers |
|---|---|---|
| tokens `seq`, `mask` | (1,27), (1,27) | tokens above, mask = 19 ones then 8 zeros |
| nucleotide embedding | (1,27,64) | node 0 (A), first 6 dims: 1.176, 0.500, 1.981, 0.366, 0.203, -0.129 |
| position embedding | (1,27,8) | position 0, first 6 dims: 0.768, -0.926, 1.567, -1.362, 0.918, 0.380 |
| concatenation | (1,27,72) | |
| Linear(72,128), GELU, times mask = $h^0$ | (1,27,128) | node 0, first 6 dims: -0.153, -0.058, -0.010, -0.021, -0.039, -0.047 |
| $A_{bb}$, $A_{bp}$, $A$ | (1,27,27) each | above |
| row-normalised $D^{-1}A$ | (1,27,27) | row 6 has 1/3 at columns 5, 7, 13 |
| after block 1, 2, 3, 4 | (1,27,128) each | L2 norm of $h_6$: 3.69 ($h^0$), 6.03, 7.09, 7.54, 7.64 |
| pooled vector $g$ | (1,128) | first 8 dims: 0.252, 0.493, -0.053, 0.241, 0.407, -0.139, -0.263, -0.018 |
| protein embedding (MS2) | (1,16) | first 6 dims: -0.221, 0.120, 0.031, -0.064, 0.218, 1.072 |
| row scalars | (1,5) | 0.653, 0.548, -2.772, 0.131, -2.918 |
| head input | (1,149) | 128 + 16 + 5 |
| head hidden | (1,256) | |
| output $\hat t$ | (1,) | 1.454 (rank-gauss units) |
| back-mapped prediction | scalar | 4.37 (rscore units) |

The prediction for this training row is 4.37 against a true 36.01 (rank-gauss units: 1.45 against 3.09). This is a training row shown only to illustrate the numbers; it also shows honestly that the model under-predicts the most extreme top of the distribution (see section 12 on strong binders). No metric was computed on it.

Figure 2 follows nucleotide 6 through the first layer of block 1.

![Message passing](architecture_figures/gnn_message_passing_example.png)

*Figure 2. One SAGE layer at nucleotide 6, and what a nucleotide can see after 0 to 4 layers.*

---

## 3. Input encoding

Each nucleotide $i$ gets a letter embedding and a position embedding, concatenated:

$$x_i=\big[\,E_{nt}[s_i]\;\|\;E_{pos}[i]\,\big]\in\mathbb{R}^{72},\qquad E_{nt}\in\mathbb{R}^{5\times64},\;E_{pos}\in\mathbb{R}^{27\times 8}$$

$$h^0_i = m_i\cdot \mathrm{GELU}(W_{in}x_i+b_{in}),\qquad W_{in}\in\mathbb{R}^{128\times72}$$

In words: every letter is looked up in a learned table of 64-number vectors (index 0, padding, is fixed at zero by `padding_idx=0`); every absolute position (0 = 5' end, up to 26) is looked up in a learned table of 8-number vectors; the two are glued into a 72-vector, mapped to 128 numbers by a linear layer and a GELU, and padded positions are set to zero (`models_gnn.py` lines 140, 141, 154, 192).

Why positions matter: message passing as used here is permutation-equivariant; without positional information the network would see a bag of letters connected by edges, and could not tell the 5' end from the 3' end or a stem near the end from one in the middle. The learned absolute position also lets the model learn the library design (sites sit at fixed offsets). The position table is 27 x 8 = 216 numbers, deliberately small.

Notice what is not fed in: the characters `(`, `)` and `.` are not node features. The structure reaches the network only through the edges (section 4). A node's paired/unpaired status therefore has to be inferred from its aggregated neighbourhood.

---

## 4. Graph construction

**Nodes**: the $n$ real nucleotides (the other $27-n$ positions are padding and masked).

**Backbone edges**: $A_{bb}[i,i+1]=A_{bb}[i+1,i]=1$ for $i=0..n-2$ (`core.py` lines 65 to 67).

**Base-pair edges**: the dot-bracket is parsed with a stack (`pairs_from_structure`, `core.py` line 32): scan left to right, push the index of every `(`; on `)` pop the last pushed index $j$ and record the pair $(j,i)$; an unbalanced string raises an error. Then $A_{bp}[j,i]=A_{bp}[i,j]=1$ (lines 68 to 70). Only round brackets occur in this dataset; any other character counts as unpaired.

**Combined adjacency** (`models_gnn.py` line 181):

$$A=\min(A_{bb}+A_{bp},\,1)\in\{0,1\}^{B\times27\times27}$$

The clamp makes a double edge count once (it cannot happen in this data, because a paired neighbour at distance one would be an impossible hairpin).

**Self loops and normalisation, exactly as coded.** The SAGE layer adds no self loop to $A$: the diagonal of $A$ is zero. The node's own state enters through a separate weight matrix (section 5). The neighbour average uses the row-normalised matrix (`norm_adj`, lines 8 to 10):

$$\bar A_{ij}=\frac{A_{ij}}{\max(\deg_i,1)},\qquad \deg_i=\sum_jA_{ij}$$

In words: each node averages its neighbours with equal weights; a padded node has degree 0, its row stays zero (the `clamp(min=1)` prevents division by zero). Padded nodes have no edges, so they neither send nor receive messages, and in addition every block multiplies its output by the mask, so padded rows of $h$ are exactly 0 after each block.

For the example, node 6 (G, next to the bulge) has neighbours 5, 7 (backbone) and 13 (its partner C), so row 6 of $\bar A$ is $1/3$ at those three columns (verified numerically). Note that the layer sees only the union $A$; it does not know which neighbours are backbone and which are pairs (the `rel` variant of section 11 does).

---

## 5. The GraphSAGE layer, the residual block, receptive field

**Layer** (class `SAGELayer`, lines 25 to 32). Two linear maps, one with bias for the node itself, one without bias for the neighbour mean:

$$z_i = W_s h_i + b_s + W_n\,\frac{1}{\max(\deg_i,1)}\sum_{j:\,A_{ij}=1}h_j,\qquad W_s,W_n\in\mathbb{R}^{128\times128},\;b_s\in\mathbb{R}^{128}$$

In matrix form for a whole graph: $Z=HW_s^\top+b_s+\bar A\,H\,W_n^\top$. In words: a nucleotide's new message is a learned transformation of its own state plus a learned transformation of the average state of the nucleotides it is connected to.

**Block** (class `Block`, lines 95 to 107). Post-norm residual:

$$o = \mathrm{Dropout}_{0.2}\Big(\mathrm{GELU}\big(\mathrm{LayerNorm}(z)\big)\Big),\qquad h\leftarrow m\odot(h+o)$$

Order exactly as coded: layer, LayerNorm (128 channels, learned scale and shift, over the channel axis of each node), GELU (exact erf form), dropout, then add to the unchanged input $h$ (identity skip), then multiply by the mask. There is no norm before the layer and no nonlinearity after the addition.

**Depth.** 4 blocks, hidden size 128, separate weights in every block.

**Parameters per block**: $W_s$ with bias 16,512; $W_n$ 16,384; LayerNorm 256; total 33,152. Four blocks: 132,608.

**Receptive field.** One layer mixes direct neighbours, so after $k$ blocks node $i$ has received information from all nodes within $k$ edges (backbone or pair) of it. On the example graph, nucleotide 6 sees 1, 4, 8, 12 and 15 of the 19 nodes after 0, 1, 2, 3, 4 layers; across all nodes, the count after 4 layers ranges from 9 (nodes 0, 9, 10, 18) to 17 (node 14). The pair edges act as shortcuts across the stem: without them the two strands are connected only through the hairpin loop. Whole-RNA information is only combined at the pooling step.

---

## 6. Pooling

Masked mean over real nodes (`Pool`, kind `mean`, lines 119 to 122):

$$g=\frac{\sum_{i=1}^{27}m_i\,h^4_i}{\max(\sum_im_i,1)}\in\mathbb{R}^{128}$$

In words: average the final 128-vector over the real nucleotides only, so length-19 and length-27 RNAs give vectors on the same scale and padding contributes nothing. This operation has no parameters. The pooled vector is shape $(B,128)$. Sum, max, mean+max and attention pooling were tested in the registry (mean and sum were best and safest; attention and max overfit).

---

## 7. Head

Concatenation (`RNAGNN.forward`, lines 198 to 205):

$$u=\big[\,g\;\|\;E_{prot}[p]\;\|\;\tilde s\,\big]\in\mathbb{R}^{128+16+5=149}$$

with $E_{prot}\in\mathbb{R}^{3\times16}$ a learned embedding (one row per protein: PP7 = 0, MS2 = 1, Qb = 2) and $\tilde s$ the 5 standardised row scalars: mfe, `edit_dist_pp7`, `edit_dist_ms2`, `edit_dist_qb`, own-WT distance. The standardisation $(s-\mu_{train})/(\sigma_{train}+10^{-6})$ uses train rows of the current split only (`core.py` line 216) and is applied to all rows.

MLP:

$$\hat t=W_2\,\mathrm{Dropout}_{0.2}\big(\mathrm{GELU}(W_1u+b_1)\big)+b_2,\quad W_1\in\mathbb{R}^{256\times149},\;W_2\in\mathbb{R}^{1\times256}$$

The output $\hat t$ is a scalar per row in rank-gauss units (section 8).

**Why the protein id comes after pooling.** The nodes and the pooled vector are shared across proteins and describe only the RNA; the protein then acts as a learned offset and small modifier on top of a common RNA representation. Verified consequences: the pooled vector does not encode the protein (a linear probe decodes the protein from the pooled vector at 0.34 against chance 0.33; VAL, INTERPRETABILITY) while protein identity matters mostly as an offset (permutation drop 0.02 to 0.06). Injecting the id at the nodes as well (the `both` setting) was tried in the sweep and not selected.

**Why the row scalars enter at the head.** They are properties of the whole RNA (folding energy and distances to wild types), not of individual nucleotides, so they have no natural node and are best combined with the graph summary. Added to the `rel` model with rank-gauss they gave a small, sign-consistent VAL gain (+0.009 +- 0.006, 3/3 seeds).

---

## 8. Target transformation

The network is trained on a transformed target, not on `rscore`.

**Fit (per protein, TRAIN rows only; `core.make_target`, mode `rg`, lines 149 to 183).** For protein $p$ let $S_p$ be the sorted train `rscore` values and $n_p=|S_p|$. For any row of that protein with value $y$ (train, validation or test):

$$q=\frac{\#\{s\in S_p: s<y\}+0.5}{n_p+1},\qquad t=\Phi^{-1}\!\big(\mathrm{clip}(q,\,10^{-4},\,1-10^{-4})\big)$$

`np.searchsorted(srt, y)` with its default left side returns the count of train values strictly below $y$, so a train row with $r$ values below it gets $q=(r+0.5)/(n_p+1)$, a validation value above the maximum gets $q=(n_p+0.5)/(n_p+1)$. In words: replace every score by its within-protein quantile and then by the standard-normal value at that quantile. The clipping bounds $t$ to $\pm3.719$. The result has mean 0, sd 1 and a Gaussian shape for each protein (verified: skew -0.01, excess kurtosis -0.03). Each protein is treated separately, so PP7, MS2 and Qb all sit on the same scale; their raw offsets and spreads (Qb std 33, MS2 std 9.9) disappear.

**Inverse (prediction back to `rscore`).** For protein $p$ (lines 176 to 179):

$$\hat y=\mathrm{quantile}\big(S_p,\;\Phi(\mathrm{clip}(\hat t,-4,4))\big)$$

with NumPy's default linear interpolation between sorted train values. In words: a predicted $\hat t=0$ becomes the protein's median train score, $\hat t=2$ the 97.7th percentile and so on. Predictions can never leave the train range of the protein, which compresses the extreme tails.

**Fallback for a protein without train rows.** Not present in the locked recipe's code path: `core.make_target` builds statistics only for proteins that occur in the train rows; a protein with no train rows would be passed through unmapped (the inverse leaves `r = p` for it). The locked id-embedding model is therefore only valid for proteins seen in training. The pooled-quantile back-map exists only in the protein-agnostic variant (`protein_agnostic_cd/agnostic_cd.py`, section 11), where a protein without train rows is mapped with the quantiles of all train rows pooled.

**Real train quantiles (split B, rscore units):**

| protein | n train | min | 1% | 5% | 25% | median | 75% | 95% | 99% | max |
|---|---|---|---|---|---|---|---|---|---|---|
| PP7 | 5,508 | -220.5 | -106.9 | -44.2 | -5.88 | -0.47 | 1.75 | 5.30 | 9.35 | 16.3 |
| MS2 | 5,494 | -86.4 | -45.2 | -23.9 | -4.99 | -1.67 | -0.15 | 6.06 | 15.5 | 42.7 |
| Qb | 5,146 | -234.5 | -135.0 | -88.9 | -16.3 | 0.69 | 2.63 | 7.00 | 12.5 | 29.4 |

Back-map of a few $\hat t$ (train-quantile at $\Phi(\hat t)$):

| $\hat t$ | -2 | -1 | 0 | +1 | +2 |
|---|---|---|---|---|---|
| PP7 | -74.6 | -12.9 | -0.47 | 2.72 | 7.02 |
| MS2 | -34.2 | -8.80 | -1.67 | 1.35 | 10.1 |
| Qb | -112.8 | -43.2 | 0.69 | 3.77 | 9.46 |

The same $\hat t=-2$ means very different raw scores in different proteins; this is the point of the per-protein fit. In the worked example, 36.014 has 5,489 of the 5,494 MS2 train values below it, so $q=5489.5/5495=0.99900$ and $t=\Phi^{-1}(q)=3.090$.

**Why it matters for a heavy tail.** In raw units, 6% of rows (those below -50) account for 77% of the squared deviation of the pooled target (VAL/TRAIN diagnostics in INTERPRETABILITY/FINAL_FINDINGS Q-A); under rank-gauss the same rows carry 21% by construction. The trained z-target models spend 69% of their squared error on these rows, rank-gauss models about 11% (VAL). The transform is monotone, so the rank order inside a protein is untouched; it only changes what the loss pays attention to. A matched control (per-protein z-score, tail kept) did not help, so the gain is from the shape of the target, not only from equalising the scale (VAL, section 12). Costs: rank-gauss does not improve and can worsen original-scale errors (RMSE, R2).

![Target transform](architecture_figures/gnn_target_transform.png)

*Figure 3. Train rscore distributions per protein (top), rank-gauss targets (bottom), and the monotone map (right).*

---

## 9. Loss and optimisation

All values from `configs.py` line 1 (`TRAIN`), the config line `GS`/`RG`, and `core.fit_one`.

- **Loss**: Huber on the rank-gauss target, element-wise then averaged over the batch:
  $$\ell(\hat t,t)=\begin{cases}\tfrac12(\hat t-t)^2&|\hat t-t|\le\delta\\ \delta\,(|\hat t-t|-\tfrac12\delta)&\text{otherwise}\end{cases},\quad\delta=1$$
  quadratic for small errors, linear for large ones, so a few badly predicted rows cannot dominate the gradient. (MSE gave the same VAL macro Spearman, 0.4391 versus 0.4427, in a matched `rel` test.)
- **Optimiser**: AdamW, lr 2e-3 (maximum), weight decay 1e-2 applied to all parameters.
- **Schedule**: `OneCycleLR`, max_lr 2e-3, `pct_start` 0.1 (10% warm-up), total steps = 60 epochs x $\lceil16148/128\rceil=127$ steps. PyTorch defaults otherwise: cosine annealing, starting lr max/25 = 8e-5 and final lr start/1e4; momentum (beta1) cycled between 0.95 and 0.85. The schedule always spans 60 epochs even if early stopping ends earlier (seed 42 stopped at epoch 42, lr about 5.0e-4 then).
- **Batch**: 128, reshuffled every epoch with a seeded generator; a batch of fewer than 2 rows would be skipped.
- **Gradient clipping**: global norm 1.0.
- **Epochs and early stopping**: at most 60 epochs; after each epoch the model predicts all validation rows, maps them back to `rscore` and computes the **macro Spearman**; the best-scoring weights are kept; training stops after 12 epochs without improvement (patience 12) and the best weights are restored. Best epochs for seeds 42, 123, 2026: 30, 30, 39.
- **Seeds**: 42, 123, 2026 (`torch.manual_seed` for initialisation, dropout and shuffling).
- **Precision**: float32. No automatic mixed precision or bf16 in the code (`core.py` has no `autocast`). The device is hard-coded to CUDA.
- **Runtime**: about 35 s per run on one GPU for split B (34.9, 33.9, 41.1 s for the three seeds), peak GPU memory about 90 MB; the model is tiny. The verification in this document ran on CPU.

---

## 10. Evaluation

For true values $y$, predictions $\hat y$ (both in `rscore` units) from `MODEL/COMMON/metrics.py`:

- **Per-protein Spearman**: rank correlation between $y$ and $\hat y$ inside one protein.
- **Macro Spearman** (selection and headline metric): the mean of the three per-protein Spearman values (`nanmean`).
- **Pooled Spearman**: one Spearman over all rows of all proteins together; it also rewards getting the between-protein offsets right.
- **Pearson**: linear correlation of the pooled rows (macro Pearson is the per-protein mean).
- $R^2=1-\sum(y-\hat y)^2/\sum(y-\bar y)^2$, MAE $=\frac1N\sum|y-\hat y|$, RMSE $=\sqrt{\frac1N\sum(y-\hat y)^2}$, all on the original scale and pooled (macro variants are per-protein means).
- Uncertainty in the reports: paired cluster bootstrap over sequence neighbourhoods (`cluster_id`), 95% interval.

**Ensembles.** A seed-averaged prediction is the arithmetic mean of the per-seed predictions on each row (three seeds for the locked recipe; the "4-architecture ensemble" averages 3 seeds each of sage, gat, gine and rel). The ensemble scores higher than the mean of the single-seed scores.

---

## 11. Variants of the same code

All variants are configurations of `RNAGNN`; they differ only in a few arguments.

| variant | change | note |
|---|---|---|
| **Locked** `sage_big_rg_scal` | arch `sage`, edges `bbbp`, cond `id` at `head`, scalars on, RG target | 181,193 parameters |
| Backbone only | `edges="bb"`, `A_bp` replaced by zeros | node paths only along the chain |
| No edges | `edges="none"` | nodes see only themselves |
| **Protein-agnostic (C and D protocols)** | `cond="none"` (no protein embedding), `scalars=True`; layer is **rel**, not SAGE; target `rg_unseen_pooled` | 242,585 parameters; head input 128 + 5 = 133 |
| `gat` | attention weights over neighbours (4 heads, additive attention) | same blocks, no neighbour matrix |
| `gine` | sum of relu(h_j + e_type) over backbone and pair edges with 2 learned edge embeddings, then an MLP; `eps` learned | knows edge types |
| `gin` | MLP((1+eps) h + sum of neighbours) | no averaging |
| `gcn` | symmetric normalised $D^{-1/2}(A+I)D^{-1/2}$ then one Linear | self loop added |
| `rel` | $W_0h+W_{bb}\bar A_{bb}h+W_{bp}\bar A_{bp}h$: separate matrices for backbone and pair neighbours | 3 matrices per layer |

**Why the C/D variant has no id embedding.** In protocols C and D the held-out protein does not appear in training or validation, so a learned embedding row for it would be untrained noise. The agnostic model sees only the RNA graph and the five row scalars (which still contain all three wild-type distances and the own-WT distance). Target statistics (`agnostic_cd.make_target`): per-protein rank-gauss for the proteins that have train rows, and the **pooled** train quantiles (all train rows together) used for the back-map of any protein without train rows. The guard asserts the held-out protein is absent from train and validation. Because the unseen protein's absolute scale is not identifiable, R2 on those folds is often negative; the ranking is what is supported (TEST macro within-protein Spearman: C 0.361, D 0.323).

**Training per split.** One model per (split, seed); statistics (scalar standardisation, rank-gauss quantiles) are recomputed from that split's train rows every time. The splits are B (primary), A, E, C_{PP7,MS2,Qb}, D_{PP7,MS2,Qb}, all with seeds 42, 123, 2026 (`LOCKED_CONFIG.md`).

---

## 12. What we learned about each component

All matched comparisons below were retrained and are documented in `INTERPRETABILITY/FINAL_FINDINGS.md` and `RESULTS/FINAL_RESEARCH_REPORT.md`. Seeds are 42, 123, 2026. These are results of related `rel` or `sage` runs, as marked; the locked recipe itself has no matched ablation for each item.

**Headline performance of the locked recipe.** Split B VAL macro Spearman 0.458 +- 0.003 (pooled 0.536 +- 0.006). Split B TEST macro Spearman 0.397 +- 0.012 (single seeds 0.409, 0.396, 0.384), seed-averaged 0.407 (95% CI 0.367 to 0.448), 4-architecture ensemble 0.418 (0.378 to 0.458). VAL to TEST gap on B -0.060 (CI -0.100 to -0.019) for the seed-averaged model. TEST on A 0.441, on E 0.392 (single-seed means). It beats the CNN by +0.063 (CI 0.035 to 0.090) and rank-gauss ExtraTrees by +0.030 (0.004 to 0.055) on B TEST.

| component | evidence | status |
|---|---|---|
| **Rank-gauss target** | VAL B: `rel` big, rank-gauss 0.4427 +- 0.0057 against global z 0.3975 +- 0.0062 (+0.045, 3/3 seeds); per-protein z 0.3978 (no gain, so not only scale); MSE equals Huber (0.4391). TEST rank-gauss minus z on B: +0.024 (CI +0.001 to +0.046), A +0.019 (+0.002 to +0.037), E +0.015 (-0.008 to +0.038). Original-scale error is not improved (RMSE worse in 3/3 VAL seeds; the back-map compresses the tail). | supported for ranking on A and B; not on E |
| **Backbone context** | VAL: the single no-edge control (seed 42) 0.333 against 0.401 for backbone edges (+0.068; the 3-seed backbone mean is 0.384) | demonstrated, one seed |
| **Base-pair edges** | VAL, six architectures retrained: +0.003 to +0.010 (mean +0.0045); `rel` big, id at head +0.028 +- 0.013 (3/3); `rel` without protein info +0.001 +- 0.010. TEST (`rel`, backbone to backbone+pair): A +0.020 (supported), B +0.002 (CI -0.015 to +0.018, not supported), E +0.047 (supported) | small and configuration dependent |
| **Protein id after pooling** | VAL: id at head versus no protein info +0.020 +- 0.016 (3/3) with pair edges, +0.004 +- 0.012 without. Protein acts mostly as an offset (permutation drop 0.02 to 0.06) | small effect |
| **Row scalars** | VAL: +0.009 +- 0.006 (3/3), `rel` big with rank-gauss | small, consistent |
| **Seed ensembles** | TEST B: single seed 0.397, 3-seed mean prediction 0.407, 4 architectures 0.418; 4-architecture ensemble beats a single locked seed by +0.021 (0.011 to 0.031) | supported |
| **Pooling** | VAL seed 42: mean 0.394, sum 0.392, max 0.373, attention 0.373 | mean is safest |
| **External features** | frozen CORAL or Omni features added to the GNN lowered VAL macro (-0.038 to -0.095) and TEST B for CORAL (-0.067, CI -0.099 to -0.034) | not helpful as tested |

Region sensitivity (VAL, inference-time masking of a single nucleotide): the 5' overhang changes the output most (0.15 to 0.17), the bulge or internal loop least (0.07 to 0.08); zeroing all edges at inference drops macro Spearman from 0.442 to 0.134 (reliance, not necessity: networks retrained without pair edges lose at most about 0.03).

**Failure modes and honest limitations.**
- **Strong binders.** Recall of the true top 10% inside the predicted top 10% is 0.38 (PP7), 0.18 (MS2), 0.18 (Qb) against chance 0.10 (VAL); Spearman inside the true top 10% is 0.14, 0.00, -0.17. The worked example (the MS2 wild type) is an instance: the model ranks it high but maps it far below its true score. Tail weighting, an auxiliary head and a two-stage model did not fix this.
- **Most stable folds.** For mfe below -10 the Spearman is about 0 to 0.2 (VAL).
- **No fold-novel evaluation.** 97.7% of VAL rows have a dot-bracket fold that occurs in training; only 80 rows have an unseen fold, so generalisation to new structures was not tested. Split B guarantees at least 3 edits between partitions, and performance falls with the distance to the nearest training sequence (VAL macro 0.532 at 3 edits, 0.430 at 4, 0.404 at 5, 0.393 at 6+), confounded with length and mfe.
- **Unseen-protein transfer is modest.** The id model cannot be used for a new protein. The protein-agnostic variant reaches TEST macro 0.361 (C) and 0.323 (D) and R2 below zero on half of the folds; in a B proxy study (VAL) the mean held-out Spearman was 0.350.
- **Validation-test gap.** The recipe was chosen and early-stopped on B validation (selection by point estimate: the top three architectures are within seed noise), so VAL numbers are optimistic; the gap on B TEST is -0.060. On E the TEST value rose, but the CI includes zero and E has no buffer between partitions (near-duplicate extrapolation).
- **Ranking, not calibration.** Original-scale RMSE and R2 are not better than the z-target (and worse on A and E TEST).
- Base-pair edges and protein id are small, interacting effects (1 to 2 seed sd); they are suggestive, not established.

---

## 13. Tables

### 13.1 Parameter table (sums to 181,193; verified by instantiating the model)

| module | shapes | parameters |
|---|---|---|
| nucleotide embedding `nt` | 5 x 64 | 320 |
| position embedding `pos` | 27 x 8 | 216 |
| input linear `inp` | 72 x 128 + 128 | 9,344 |
| block 1: $W_s$ (+bias), $W_n$, LayerNorm | 16,512 + 16,384 + 256 | 33,152 |
| block 2 | same | 33,152 |
| block 3 | same | 33,152 |
| block 4 | same | 33,152 |
| pooling | none | 0 |
| protein embedding `pemb` | 3 x 16 | 48 |
| head linear 1 | 149 x 256 + 256 | 38,400 |
| head linear 2 | 256 x 1 + 1 | 257 |
| **Total** | | **181,193** |

(9,344 + 536 for the embeddings = 9,880; four blocks 132,608; protein embedding 48; head 38,657; 9,880 + 132,608 + 48 + 38,657 = 181,193.)

### 13.2 Hyperparameters and sources

| item | value | source |
|---|---|---|
| architecture | `sage` | `configs.py` line 101 (`dict(GS, arch=a)`) |
| edges | `bbbp` (backbone + base pair) | `configs.py` line 74 |
| pooling | mean | line 74 |
| conditioning | protein id, at head | line 74 |
| hidden size | 128 | line 74 |
| layers | 4 | line 74 |
| dropout | 0.2 (blocks and head) | line 74 |
| head hidden | 256 | line 74 |
| row scalars | on (5) | line 99 (`GS`) |
| position embedding dim | 8 | `models_gnn.py` line 136 |
| nucleotide embedding dim | hidden/2 = 64 | line 140 |
| protein embedding dim | 16 | line 136 (`cond_dim`) |
| residual | yes | line 136 |
| target | per-protein rank-gauss | `configs.py` line 79 (`RG`) |
| rank clip | 1e-4 on q; back-map clip $\pm$4 on $\hat t$ | `core.py` lines 170, 179 |
| loss | Huber, delta 1.0 | `configs.py` line 1; `core.py` line 232 |
| optimiser | AdamW, lr 2e-3, wd 1e-2 | `configs.py` line 1; `core.py` line 228 |
| scheduler | OneCycle, pct_start 0.1 | `core.py` line 231 |
| batch | 128 | `configs.py` line 1 |
| epochs | 60 | `configs.py` line 1 |
| patience | 12, on val macro Spearman | `configs.py` line 1; `core.py` line 321 |
| gradient clipping | 1.0 | `core.py` line 273 |
| scalar standardisation | train rows, +1e-6 | `core.py` line 216 |
| seeds | 42, 123, 2026 | `LOCKED_CONFIG.md` |
| max length | 27 | `data.py` line 25 |

### 13.3 Reproduction

```
cd /home/ec2-user/SageMaker/finalRUN
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python MODEL/GNN/sweep.py --name sage_big_rg_scal --split B --seed 42 --force
```

(repeat for splits B A E D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb and seeds 42 123 2026; this needs a GPU and writes `ensemble_diversity/sage_big_rg_scal/<split>_seed<seed>/`). The shape and parameter checks of this document: `python MODEL/GNN/architecture_figures/verify_model.py <outdir>` (CPU, loads the seed-42 checkpoint, writes `verify_results.json`). Figures: `make_fig_architecture.py`, `make_fig_message_passing.py`, `make_fig_target_transform.py` in the same folder.

---

## 14. Glossary and a one-minute explanation

**Glossary.** *RNA aptamer*: a short RNA that binds a protein. *Nucleotide*: one letter (A, C, G, U) of the RNA. *Secondary structure / dot-bracket*: which letters pair with each other, written with brackets (pairs) and dots (unpaired). *Stem, hairpin loop, bulge*: paired helix, the unpaired turn at its tip, an unpaired nucleotide inside a stem. *Graph, node, edge*: a set of items (here nucleotides) and connections between them (chain neighbours and base pairs). *Embedding*: a learned list of numbers that represents a category (a letter, a position, a protein). *Message passing / GraphSAGE*: each node updates its vector from its own vector and the average of its neighbours. *Residual connection*: adding the layer's output to its input so information and gradients pass easily. *LayerNorm, GELU, dropout*: a rescaling of the numbers, a smooth non-linearity, and random zeroing during training to reduce overfitting. *Pooling*: collapsing the per-nucleotide vectors into one vector per RNA. *MLP head*: a small two-layer network producing the final number. *rscore*: the measured binding score. *Rank-gauss*: replacing a value by its rank within its protein and then by the matching normal-distribution value. *Huber loss*: squared error for small mistakes, absolute error for big ones. *Spearman*: correlation of ranks. *Macro Spearman*: Spearman computed within each protein and averaged. *Early stopping*: stop when the validation score stops improving. *VAL / TEST*: held-out rows used for model selection / used once for the final report. *Ensemble*: the mean of several models' predictions.

**In one minute.** We turn each RNA into a small graph: one node per nucleotide, joined along the chain and across the predicted base pairs. Each node starts from a learned letter-plus-position vector. Four rounds of GraphSAGE message passing let every nucleotide mix in information from its neighbours, so a nucleotide learns about the stem, bulge or loop it sits in. We average all nucleotide vectors into one 128-number summary of the RNA, then attach which protein it is (a learned 16-number tag) and five global numbers (folding energy and distances to the three wild types), and a small neural net turns that into one score. Because the real score has a long tail of very low values, we train on each protein's rank-transformed score, which makes the target bell-shaped, and map predictions back to the real scale with the training quantiles. It has 181,193 parameters, trains in about 35 seconds, reaches VAL macro Spearman 0.458 and TEST 0.397 on the primary split (0.407 with three seeds averaged), and ranks RNAs within a protein better than a CNN or tree models, with clear limits on very strong binders, new folds and new proteins.

---

## 15. Errata (older statements checked against the code)

1. **Protein-agnostic variant** (`RESULTS/FINAL_RESEARCH_REPORT.md`: "same graph network without any protein identity"; `protein_agnostic_cd/README.md`): it is not the SAGE network. `GNN_BIG` has `arch="rel"`, so the agnostic model uses relation-aware layers (separate matrices for backbone and pair neighbours), and its 242,585 parameters differ from the locked 181,193.
2. **Pooled-quantile fallback**: the task description and the final report associate it with the target transform in general. In `core.make_target` there is no fallback (an unseen protein would pass through unmapped); it exists only in `agnostic_cd.make_target`.
3. **"GraphSAGE with self loops"**: some summaries speak of self plus mean of neighbours. In the code no self loop is added to $A$; the self term is the separate matrix $W_s$ and the mean runs over neighbours only (a node with no neighbour gets zero from the neighbour term). The GCN layer does add self loops.
4. **Dot-bracket as a feature**: the structure tensor `st` is built but not used by this recipe (`struct_feat=False`); the dot-bracket enters only through the edges.
5. **Unused tensors**: `dist` (own-WT distance with its own standardisation, computed in `fit_one`) and `comp` (amino-acid composition) are built but unused by this recipe; the own-WT distance enters through the five scalars.
6. **Mixed precision / runtime**: no mixed precision exists; device is hard-coded `cuda`, so a CPU run requires the verification-style code path used here.
7. **Residual order**: the block is post-norm (LayerNorm directly after the layer, GELU, dropout, then adds the unchanged input); it is not the pre-norm form.
8. **OneCycle length**: the schedule is built for the full 60 epochs, so with early stopping the learning rate does not reach its end value.
9. **Validation numbers in LOCKED_CONFIG.md** (mean over seeds) are selection numbers, and the "mean" B VAL macro 0.4581 is for the mean of seeds, while seed 42 alone is 0.4580; no conflict with the code.
10. **FINAL_FINDINGS verification list** (items 1 to 8) records conflicts among older notes; the numbers quoted in this document use the corrected values (for example the no-edge control gap is 0.068 against the same seed, 0.051 against the 3-seed mean).
