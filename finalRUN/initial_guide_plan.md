# Autonomous AI Research — A51 AI × Biology Hackathon

## 1. ROLE AND MISSION

Act as an autonomous senior machine learning researcher, computational biology researcher, deep learning engineer and experimental scientist.

Your mission is to develop, train, evaluate, improve and investigate multiple machine learning architectures for the A51 RNA–protein function prediction challenge.

I will be unavailable, so work independently without requiring my intervention for ordinary research, implementation, debugging or architectural decisions.

This is an autonomous research task, not simply a software implementation task.

You are expected to:

- Implement and train multiple models.
- Investigate different research hypotheses.
- Adapt pretrained biological foundation models.
- Explore classical machine learning and deep learning.
- Implement graph neural networks and hybrid architectures.
- Analyze experimental results.
- Improve promising approaches.
- Investigate alternative methods when an approach fails.
- Conduct controlled ablation studies.
- Investigate interpretability and biological insights.
- Save every experiment, including unsuccessful experiments.
- Archive completed models, checkpoints, results and implementation files to AWS S3.
- Continue working autonomously and selecting meaningful new experiments.

Do not stop after completing the initial model list. Continue investigating promising approaches based on the experimental evidence.

Do not overengineer the project. Prioritize actual training, meaningful results, scientific rigor and reproducibility.

## 2. UNDERSTAND THE PROJECT FIRST

Before selecting any approach, inspect:

- The existing repository and its structure.
- `AGENTS.md`, `CLAUDE.md` and applicable project instructions.
- Available project skills and subagents.
- The A51 hackathon problem statement.
- The A51 judging criteria.
- Dataset documentation and CSV files.
- Previous EDA findings.
- Existing dataset preprocessing.
- Approved dataset split manifests.
- Relevant research papers and repositories.
- Available pretrained model checkpoints.
- Existing AWS S3 configuration.
- Available GPU, GPU memory, CPU, RAM and disk space.

Start the model experiments from scratch using clean initializations or the original authorized pretrained checkpoints.

Preserve the approved dataset splits, existing EDA findings and useful project infrastructure.

Understand the actual scientific problem before implementing models.

The supervised learning task is:

**RNA sequence + protein sequence + optional structural and external biological information → continuous `rscore` prediction.**

`rscore` measures responsiveness in a fluorescence repression assay. It is not raw fluorescence, a probability or a direct binding affinity measurement.

According to the hackathon documents, the dataset contains:

- 25,063 experimental measurements.
- 9,850 RNA constructs.
- RNA sequences approximately 14–27 nucleotides long.
- Three proteins: MS2, PP7 and Qβ.
- Supplied RNA secondary structures.
- Folding free energies.
- Wild-type sequence distances.
- Multiple measurements of the same RNA against different proteins.
- Experimental replicates.

Verify these details against the actual local dataset.

The central research question is:

**Can external biological information improve assay-specific function prediction and out-of-distribution generalization?**

The four judging criteria are:

1. Originality.
2. Generalization.
3. Scientific rigor.
4. Scientific insight.

Do not optimize exclusively for a single numerical metric. A scientifically defensible result, including a negative result, is valuable.

## 3. CONTINUOUS AUTONOMOUS RESEARCH LOOP

Follow this workflow continuously:

1. Review the current experimental findings.
2. Identify an important limitation or promising research hypothesis.
3. Design a controlled experiment.
4. Create a dedicated experiment subfolder.
5. Implement the necessary architecture or changes.
6. Perform correctness and leakage checks.
7. Train the model.
8. Evaluate it using the approved validation protocol.
9. Analyze and interpret the results.
10. Save the code, configuration, metrics, predictions and checkpoints.
11. Archive the completed experiment to AWS S3.
12. Verify that the uploaded artifacts are recoverable.
13. Update the central experiment registry.
14. Select the next experiment based on the evidence.
15. Repeat.

Do not wait for my approval for routine research decisions.

If an approach fails:

- Investigate the cause.
- Attempt reasonable fixes.
- Reduce computational requirements if necessary.
- Document the failure and its explanation.
- Archive useful findings.
- Move to another promising approach.

Do not allow one difficult experiment to block the entire research process.

Maintain persistent research state so that the session can resume after an interruption without repeating completed experiments.

Do not terminate merely because the initially requested architectures have been implemented. Continue with new meaningful experiments, improvements, ablations and scientific analysis.

## 4. USE SUBAGENTS

Act as the lead research coordinator and use available subagents to parallelize independent tasks.

Suggested responsibilities:

### Agent 1 — CORAL

- Inspect the original architecture.
- Extract intermediate representations.
- Implement shallow and deeper adaptation.
- Investigate LoRA.
- Improve CORAL-based regression.

### Agent 2 — OmniBioTE / OmniBinder

- Inspect the original architecture.
- Investigate intermediate transformer representations.
- Implement progressive internal adaptation.
- Investigate pooling strategies and LoRA.

### Agent 3 — Graph neural networks

- Construct RNA molecular graphs.
- Implement standalone GNNs.
- Investigate structural edge ablations.
- Develop protein-conditioned GNNs.
- Implement hybrid GNN architectures.

### Agent 4 — Classical machine learning

- Develop strong statistical and classical ML baselines.
- Investigate biological descriptors.
- Explore kernel methods and tree-based regression.
- Investigate classical ML on pretrained embeddings.

### Agent 5 — Research and alternative architectures

- Investigate relevant scientific literature.
- Find appropriate external biological representations.
- Propose evidence-driven architectural improvements.
- Investigate cross-assay transfer learning.

### Agent 6 — Evaluation and interpretability

- Audit data leakage.
- Verify benchmark consistency.
- Analyze errors and uncertainties.
- Investigate interpretability.
- Generate scientific visualizations.

These roles are suggestions. Create additional subagents when useful and supported.

Assign agents separate implementation directories to avoid conflicting file modifications.

The lead agent must coordinate shared utilities, GPU allocation, experiment registration and S3 archival.

Do not allow multiple subagents to overwrite the same files or independently saturate the same GPU.

## 5. COMPUTATIONAL RESOURCE MANAGEMENT

Inspect the available hardware and use it efficiently.

- Use the GPU for neural network training and pretrained model inference.
- Use mixed precision where numerically appropriate.
- Use efficient batching.
- Cache frozen pretrained embeddings.
- Cache RNA graph construction.
- Use gradient accumulation where necessary.
- Use gradient checkpointing for larger models when beneficial.
- Parallelize independent CPU-based experiments.
- Use CPU resources for classical ML, statistical analysis and preprocessing when appropriate.
- Use available GPUs for supported accelerated classical ML algorithms where beneficial.
- If multiple GPUs are available, schedule independent experiments appropriately.

Monitor:

- GPU utilization.
- GPU memory.
- CPU utilization.
- RAM.
- Available disk space.
- Training throughput.
- Running processes.

If CUDA out-of-memory errors occur:

- Reduce batch size.
- Use gradient accumulation.
- Enable gradient checkpointing.
- Reduce adaptation depth.
- Use parameter-efficient adaptation.
- Investigate smaller compatible checkpoints where justified.

Do not launch unnecessary duplicate jobs.

Use only available and authorized computational resources. Do not provision additional paid resources or change infrastructure permissions without authorization.

## 6. MANDATORY AWS S3 STORAGE AND ARCHIVAL PROTOCOL

AWS S3 must be used as the durable storage location for completed experimental artifacts.

### Initial setup

- Inspect the existing AWS configuration.
- Identify the authorized S3 bucket and project prefix from existing configuration, environment variables or repository documentation.
- Verify that the available AWS credentials permit the required uploads and verification.
- Use the existing authenticated AWS environment.
- Do not expose credentials in source code, logs, configuration files or reports.
- Do not create a new bucket, change access policies or make artifacts publicly accessible.

If no authorized S3 destination can be identified, record the blocker, preserve local artifacts and continue feasible experiments without guessing a destination.

### After completing each model or experiment

Before moving to the next scheduled model, archive the completed experiment to S3.

Upload:

- Model implementation.
- Training and evaluation scripts.
- Experiment configuration.
- Best model checkpoint.
- Final checkpoint where useful.
- Intermediate checkpoints needed for resuming.
- Training logs.
- Evaluation metrics.
- Predictions.
- Generated plots and visualizations.
- Experiment README.
- Research findings.
- Environment and dependency information.
- Split-manifest version and dataset fingerprint.
- Relevant reproducibility metadata.

Use a structure similar to:

```text
s3://<authorized-bucket>/<project-prefix>/
├── CORAL/
│   ├── frozen/
│   ├── intermediate/
│   ├── deep_intermediate/
│   ├── lora/
│   └── hybrid_gnn/
├── OMNI/
├── GNN/
├── CLASSICAL_ML/
├── DEEP_LEARNING/
├── TRANSFER_LEARNING/
├── ENSEMBLE/
├── INTERPRETABILITY/
├── CACHES/
└── RESULTS/
```

Within each experiment, distinguish split, fold, seed and run ID.

Never overwrite previous experiments or their results.

### Upload verification

Before removing any local experimental artifact:

1. Confirm that the upload completed successfully.
2. Verify that the expected S3 objects exist.
3. Verify their sizes and reliable checksums where supported.
4. Save the exact S3 URI in the experiment registry.
5. Confirm that the artifact can be restored.
6. Only then consider removing the local copy if necessary.

Do not treat an S3 ETag as a universal MD5 checksum, especially for multipart uploads.

Never delete local artifacts following an incomplete or failed upload.

Prefer verified copy-then-cleanup over an unverified destructive move.

### Disk space management

Continuously monitor available local storage.

If disk space becomes limited:

- Upload completed model checkpoints to S3.
- Upload large embedding caches that are no longer immediately required.
- Upload inactive pretrained checkpoint copies.
- Upload completed prediction files and experiment outputs.
- Upload large intermediate artifacts that may be useful for future experiments.
- Verify the uploads before removing local copies.
- Remove redundant generated artifacts only when their durable copies are confirmed.

Do not delete:

- The original dataset.
- Approved split manifests.
- Source code.
- Configuration files.
- The central experiment registry.
- Active checkpoints required by running experiments.
- Files belonging to unrelated projects.

Keep lightweight source code, configurations, metrics, summaries and S3 artifact references locally wherever practical.

Do not wait until disk space is completely exhausted before managing storage.

If a later experiment requires an archived artifact, retrieve it from S3 and verify its integrity before use.

If S3 uploads fail, retain the affected artifacts locally, record the issue, retry when appropriate and continue other feasible work.

Do not upload credentials, unrelated personal files or sensitive environment information.

The objective is to maintain a continuous research workflow without losing completed models or results.

## 7. NON-NEGOTIABLE DATA SPLITTING PROTOCOL

The dataset splits have already been designed and approved.

**Do not regenerate, alter or redesign them.**

Use the existing saved split manifests.

### Split A — RNA-site holdout

Approximately:

- Train: 70%.
- Validation: 15%.
- Test: 15%.

No identical RNA sequence may appear across partitions.

### Split B — RNA sequence-neighborhood holdout

This is the PRIMARY research benchmark.

Approximately:

- Train: 64%.
- Validation: 14%.
- Test: 14%.
- Excluded: 8%.

The previous split analysis reports:

- Every validation/test RNA is at least three edits from every training RNA.
- Zero percent of test RNAs are within two edits of training RNAs.
- Approximately 71.4% of test RNAs are at least four edits away.
- Approximately 796 boundary sequences were excluded.
- Approximately 96% of test RNA sequences share their exact fold with a training RNA.

Verify these properties using the saved manifests and existing audit results.

This benchmark evaluates RNA sequence-neighborhood generalization. It does not establish generalization to completely unseen structural folds.

### Split C — Leave-one-protein-out

Use all three existing folds:

- Train and validate on MS2 and PP7; evaluate transfer to Qβ.
- Train and validate on MS2 and Qβ; evaluate transfer to PP7.
- Train and validate on PP7 and Qβ; evaluate transfer to MS2.

### Split D — Dual-cold generalization

Use all three existing folds where both the test RNA neighborhood and test protein are unseen during training.

The excluded measurements are intentional.

### Split E — Wild-type distance generalization

Use the approved manifest:

- Training: at most eight edits from wild type.
- Validation: nine edits.
- Testing: at least ten edits.

Follow the actual implemented definition of wild-type distance.

### Evaluation rules

- Every architecture must support all applicable split protocols and folds.
- Train independent model instances for each split.
- Start from clean initializations or original authorized pretrained checkpoints.
- Never reuse assay-trained weights across splits if that exposes held-out labels.
- Fit normalization, imputation, dimensionality reduction and learned feature selection on training data only.
- Preserve replicate grouping.
- Perform augmentation after splitting.
- Do not use excluded measurements as additional supervised training data.
- Do not modify benchmark assignments to improve performance.
- Do not introduce held-out experimental labels into graph construction.

Use Split B validation as the primary research and model-selection benchmark.

Evaluate promising configurations independently across A, C, D and E.

Because the split protocols may overlap, do not use results from another protocol to tune a model if those results expose examples reserved for its own test partition.

Keep test sets untouched during autonomous model development. Final test evaluation must follow the project's explicit evaluation authorization and use locked model configurations.

Report all completed, pending, skipped and failed split experiments.

Never claim that validation performance is final test performance.

## 8. REPOSITORY ORGANIZATION

All model-specific implementation files must be placed under `MODEL/`.

Every distinct research approach must have a separate, clearly named subfolder.

Use a structure similar to:

```text
MODEL/
├── CORAL/
│   ├── frozen/
│   ├── frozen_intermediate/
│   ├── intermediate/
│   ├── deep_intermediate/
│   ├── lora/
│   ├── hybrid_gnn/
│   └── classification/
│
├── OMNI/
│   ├── frozen/
│   ├── frozen_intermediate/
│   ├── intermediate/
│   ├── deep_intermediate/
│   ├── lora/
│   ├── hybrid_gnn/
│   └── classification/
│
├── GNN/
│   ├── backbone_only/
│   ├── backbone_basepair/
│   ├── edge_aware_gnn/
│   ├── protein_conditioned/
│   └── pretrained_node_features/
│
├── CLASSICAL_ML/
│   ├── ridge/
│   ├── elastic_net/
│   ├── random_forest/
│   ├── extra_trees/
│   ├── catboost/
│   ├── lightgbm/
│   ├── xgboost/
│   └── kernel_methods/
│
├── DEEP_LEARNING/
│   ├── mlp/
│   ├── cnn/
│   ├── transformer/
│   ├── sequence_structure/
│   └── multitask/
│
├── TRANSFER_LEARNING/
├── ENSEMBLE/
├── INTERPRETABILITY/
├── COMMON/
├── RESULTS/
└── README.md
```

This structure is illustrative.

Create additional folders whenever a new architecture or research approach is investigated.

Only create directories for approaches that are actually implemented or actively being investigated.

Each experiment should have a structure similar to:

```text
experiment_name/
├── README.md
├── config.yaml
├── model.py
├── train.py
├── evaluate.py
├── results/
│   ├── metrics.json
│   ├── predictions.csv
│   ├── training_log.csv
│   └── figures/
├── checkpoints/
└── artifacts_manifest.json
```

The artifact manifest must include the corresponding S3 URIs.

Reuse shared utilities from `MODEL/COMMON/` rather than duplicating complete training pipelines.

Every experiment must have a reproducible execution command.

Create `classification/` folders only where necessary to preserve or reproduce the original upstream classification models.

The primary hackathon objective remains continuous regression.

Do not commit large checkpoints or embedding caches to Git.

## 9. CORE EXPERIMENTS — CORAL

Repository:

https://github.com/MarioCatalano99/Coral

Inspect the actual implementation, checkpoint, tokenizers and tensor dimensions.

Investigate the following configurations independently:

### A1 — Frozen model

- Freeze all pretrained layers.
- Extract the representation before the original prediction head.
- Replace the classification head with a regression MLP.
- Train only the regression head.

### A2 — Frozen intermediate representations

Investigate:

- RNA and protein representations before cross-modal interaction.
- Representations after the first cross-modal layer.
- Representations after the final cross-modal layer.
- Separate RNA and protein pooling.
- Alternative feature fusion strategies.

Keep pretrained parameters frozen and train equivalent regression heads.

### A3 — Shallow intermediate adaptation

- Select a promising representation.
- Adapt one cross-modal layer.
- Train the regression head jointly.
- Keep the remaining pretrained parameters frozen.

### A4 — Deeper intermediate adaptation

Progressively investigate:

- Adaptation of both cross-modal layers where supported.
- Adaptation of the final RNA encoder blocks.
- Adaptation of the final protein encoder blocks.
- LoRA-based adaptation.
- Combinations of cross-modal and backbone adaptation.

Increase adaptation depth only when supported by validation evidence or a clear research hypothesis.

Do not blindly unfreeze the complete model.

### A5 — CORAL with RNA GNN

Implement corresponding GNN-enhanced versions of the frozen, frozen-intermediate, shallow-adaptation and deeper-adaptation configurations.

## 10. CORE EXPERIMENTS — OMNIBIOTE / OMNIBINDER

Repository:

https://github.com/nyuolab/OmniBioTE

Inspect its actual architecture and checkpoint interface.

### B1 — Frozen model

- Freeze all pretrained layers.
- Extract the original pre-head representation.
- Replace the affinity prediction head with a regression MLP.
- Bypass the original binding-energy output rescaling.

### B2 — Frozen intermediate representations

Investigate:

- Early transformer blocks where useful.
- Middle transformer blocks.
- Near-final transformer blocks.
- Final transformer block.
- Original first-token pooling.
- Masked RNA and protein pooling.
- Learnable combinations of selected intermediate layers.

### B3 — Shallow adaptation

Adapt one selected transformer block and train the regression head jointly.

### B4 — Deeper adaptation

Progressively investigate adaptation of:

- Two transformer blocks.
- Four transformer blocks.
- Additional blocks when scientifically justified.
- LoRA adapters.
- Other suitable parameter-efficient adaptation strategies.

### B5 — Omni with RNA GNN

Implement corresponding GNN-enhanced versions of all major pretrained configurations.

### Adaptation requirements for both models

- Verify that adapted layers lie at or before the feature extraction point.
- Verify that intended trainable parameters receive gradients.
- Verify that trainable weights actually change.
- Use lower learning rates for pretrained parameters than newly initialized parameters.
- Recompute representations during training whenever their underlying layers are trainable.
- Cache representations only when their producing parameters are frozen.
- Record exact trainable parameter counts, extracted layers and adaptation depths.

## 11. CORE EXPERIMENTS — RNA GRAPH NEURAL NETWORKS

Implement standalone molecular RNA GNNs.

The dataset contains thousands of RNA variants but only three proteins. Therefore, prioritize RNA structural representation and use protein information to condition the predictions.

### Graph construction

- Nodes: individual RNA nucleotides.
- Backbone edges: neighboring nucleotides.
- Base-pair edges: paired nucleotides from supplied secondary structures.
- Node features: nucleotide identity and sequence position.
- Optional node features: loop, stem, bulge and other justified biological properties.
- Edge features: relation type and justified structural information.

Verify the alignment between RNA sequences and secondary structures.

### Architectures to investigate

- GCN.
- GraphSAGE.
- GAT.
- GIN/GINE.
- Edge-aware message passing.
- Residual GNNs.
- Protein-conditioned GNNs.
- Alternative graph pooling methods.
- Attention-based pooling.

Begin with lightweight architectures and increase complexity when supported by results.

### Mandatory structural ablation

Compare:

1. Backbone-only RNA graphs.
2. Backbone plus base-pair RNA graphs.

Keep all other architectural components comparable.

Do not attribute improvements to base-pair edges if additional features or substantially increased capacity confound the comparison.

### Protein conditioning

For familiar-protein benchmarks, investigate protein identity as a simple baseline.

For protein holdout and dual-cold benchmarks, use sequence-based conditioning that can represent an unseen protein.

## 12. CORE EXPERIMENTS — HYBRID PRETRAINED MODELS AND GNNs

Combine CORAL and Omni independently with the RNA GNN.

Initial architecture:

- Branch 1: pretrained RNA–protein pair representation.
- Branch 2: RNA molecular graph representation.
- Feature fusion.
- Regression head.

Initially use pooled-vector fusion to avoid alignment problems between multi-nucleotide pretrained tokens and nucleotide-level graph nodes.

For BOTH CORAL and Omni, implement the following controlled comparisons:

| Pretrained configuration | Without GNN | With GNN |
|---|---|---|
| Frozen final representation | Required | Required |
| Frozen intermediate representation | Required | Required |
| Shallow internal adaptation | Required | Required |
| Deeper internal adaptation | Required | Required |

Keep the pretrained checkpoint, extracted layer, adaptation depth, split and optimization settings comparable for each paired experiment.

After simple feature concatenation, investigate more advanced fusion when justified:

- Gated fusion.
- Bilinear fusion.
- Cross-attention.
- Protein-conditioned graph message passing.
- Residual fusion.
- Learnable weighting of representations.

If introducing pretrained token embeddings directly into graph nodes, implement and verify nucleotide-token alignment.

## 13. ADDITIONAL AUTONOMOUS RESEARCH DIRECTIONS

Do not restrict yourself to the core experiments.

Continue investigating new approaches based on biological reasoning, scientific literature and validation findings.

### Classical machine learning

Investigate:

- Ridge regression.
- Elastic Net.
- Random Forest.
- Extra Trees.
- CatBoost.
- LightGBM.
- XGBoost.
- Support vector regression.
- Kernel ridge regression.
- Sequence-similarity kernels.
- Gaussian processes where computationally feasible.

Potential features:

- Nucleotide composition.
- K-mer frequencies.
- RNA length.
- Folding free energy.
- Stem length.
- Loop composition.
- Bulge size.
- Base-pair identities.
- Structural descriptors.
- Distances from wild-type sequences.
- Protein sequence descriptors.
- Pretrained intermediate embeddings.
- Combinations of biological features and pretrained representations.

Establish strong assay-only baselines.

Do not assume deep learning will outperform classical ML.

### Deep learning from scratch

Investigate:

- One-hot sequence CNNs.
- Residual CNNs.
- Sequence-and-structure CNNs.
- Lightweight Transformers.
- Bidirectional recurrent models.
- Protein-conditioned networks.
- Multi-task learning.
- Residual prediction models.

Investigate whether learning jointly across the three proteins improves performance compared with protein-specific models.

Only use separate protein-specific prediction heads where the evaluation protocol permits familiar protein identities.

The original source study is:

https://doi.org/10.1038/s41467-021-21578-6

Repository:

https://github.com/OrensteinLab/SynRBPbind

Reuse its architecture as a possible baseline and retrain it under our approved splits.

Do not use source-study pretrained weights as independent external knowledge if they may have learned from held-out assay examples.

### Other pretrained biological foundation models

Investigate relevant alternatives, including:

- RNA-FM.
- RiNALMo.
- RibonanzaNet.
- ESM-2.
- LucaOne.
- ProRB, if compatible weights are available and permitted.
- Other scientifically relevant RNA–protein models.

Possible experiments:

- Frozen embedding extraction.
- Layer-wise representation analysis.
- Learnable weighted combinations of intermediate layers.
- Partial fine-tuning.
- Parameter-efficient fine-tuning.
- Different pooling methods.
- Structural feature fusion.
- Pretrained embeddings as GNN node features.
- Classical ML on pretrained embeddings.

Check model licenses, checkpoint availability and known training-data overlap.

All external data must comply with the hackathon's public-data requirements.

### Cross-assay transfer learning

Investigate the external MS2 affinity dataset mentioned in the hackathon brief:

Buenrostro et al., Nature Biotechnology, 2014.

https://doi.org/10.1038/nbt.2880

Potential approaches:

- Pretrain an RNA encoder on external affinity data.
- Fine-tune the encoder on `rscore`.
- Multi-task learning with separate affinity and responsiveness heads.
- Auxiliary affinity prediction.
- Transfer of structural representations.
- Domain adaptation between in-vitro and in-vivo measurements.

Never treat binding affinity and `rscore` as interchangeable targets.

Audit sequence overlap and neighborhood overlap with the reserved partitions.

Distinguish experiments using known external measurements of held-out RNAs from experiments predicting genuinely unseen sequences.

### Biologically informed architectures

Investigate:

- Structural descriptors combined with pretrained representations.
- Protein-specific RNA recognition patterns.
- Stem, loop and bulge feature branches.
- Folding-energy-aware models.
- Protein-conditioned feature modulation.
- Models designed to distinguish protein specificity.
- RNA similarity-based prediction.
- Residual learning on top of classical models.

### Ensembles

After identifying strong individual models, investigate:

- Simple averaging.
- Validation-selected weighted averaging.
- CORAL and Omni ensembles.
- Classical ML and neural model ensembles.
- GNN and pretrained model ensembles.
- Stacking using appropriate out-of-fold predictions.

Never optimize ensemble weights using test data.

## 14. EVIDENCE-DRIVEN EXPERIMENT SELECTION

Do not simply execute a predetermined list and stop.

Use the results to decide what should happen next.

For example:

- If intermediate representations outperform final representations, investigate neighboring layers.
- If one-layer adaptation improves performance, investigate deeper adaptation.
- If deeper adaptation overfits, investigate LoRA, smaller learning rates and regularization.
- If GNNs improve generalization, investigate graph connectivity and structural edge types.
- If GNNs do not improve performance, investigate whether pretrained representations already encode similar structural information.
- If classical ML performs strongly, combine biological features with pretrained embeddings.
- If some proteins perform poorly, investigate protein conditioning and target distributions.
- If distant RNA sequences consistently produce large errors, investigate structural or sequence-dependent explanations.
- If strong binders are poorly predicted, investigate target imbalance and alternative regression objectives.
- If different models make complementary errors, investigate ensembles.
- If predictions are poorly calibrated, investigate validation-based calibration and alternative regression heads.

Use inexpensive screening experiments before committing substantial GPU resources.

Do not perform exhaustive brute-force hyperparameter searches without justification.

Clearly distinguish screening results from fully trained and independently evaluated models.

Every new approach must have a clear research hypothesis and its own experiment folder.

## 15. TRAINING REQUIREMENTS

Use reasonable scientific defaults:

- MSE and Huber loss as initial regression objectives.
- Unrestricted continuous regression outputs.
- No sigmoid restriction on raw `rscore`.
- Training-only target standardization.
- Appropriate regularization.
- AdamW for relevant neural architectures.
- Separate learning rates for pretrained and newly initialized parameters.
- Mixed precision where supported.
- Gradient clipping when necessary.
- Checkpointing.
- Early stopping based on validation performance.
- Small-batch smoke tests.
- Input shape and gradient verification.
- Reproducible random seeds.

Use seed 42 initially.

Repeat promising experiments using additional seeds such as 123 and 2026.

Investigate alternative loss functions when justified by observed failure modes.

Verify that no target-derived information enters model inputs.

## 16. STANDARDIZED EVALUATION

For every completed experiment and applicable split/fold, report:

- Pearson correlation.
- Spearman correlation.
- R².
- RMSE.
- MAE.
- Training performance.
- Validation performance.
- Per-protein performance.
- Macro-averaged per-protein performance where defined.
- Number of trainable parameters.
- Training duration.
- Inference duration where relevant.
- Peak GPU memory where measurable.

Use RNA-site or sequence-neighborhood grouped bootstrap confidence intervals for important comparisons.

For repeated experiments, report mean and standard deviation.

Use identical benchmark manifests across architectures.

Do not claim improvement based solely on a tiny metric difference without checking uncertainty and consistency.

Report results for all applicable splits. If some experiments are incomplete, clearly identify them in the comparison table.

## 17. INTERPRETABILITY AND SCIENTIFIC INSIGHT

Interpretability is an important research direction, not merely a presentation feature.

Investigate scientifically useful analyses, including:

- Classical ML feature importance.
- SHAP.
- Permutation importance.
- Integrated gradients.
- Nucleotide masking.
- Nucleotide attribution.
- Base-pair edge ablation.
- Stem, loop and bulge sensitivity.
- Layer-wise representation quality.
- Attention visualization with appropriate limitations.
- Embedding visualization using PCA or UMAP.
- Prediction errors against sequence distance.
- Prediction errors against folding energy.
- Errors by RNA design family.
- Errors by protein.
- Errors by structural characteristics.
- Errors on strong and weak binders.
- Differences between predictions with and without GNNs.
- Complementarity between classical ML and foundation models.

Generate clear visualizations for meaningful findings.

Use validation data for exploratory interpretability that may influence model development.

Do not interpret feature importance or attention weights as proof of biological causality.

The objective is to understand why a model succeeds or fails and what the results reveal about RNA–protein recognition.

## 18. CONTINUOUS EXPERIMENT REGISTRY

Maintain a centralized registry under `MODEL/RESULTS/`.

For every experiment, record:

- Experiment ID.
- Model family.
- Architecture.
- Research hypothesis.
- Pretrained checkpoint.
- Extracted layers.
- Adapted layers.
- GNN configuration.
- Input features.
- Split protocol and fold.
- Random seed.
- Hyperparameters.
- Trainable parameter count.
- Computational requirements.
- Evaluation metrics.
- Local artifact locations.
- S3 artifact locations.
- S3 upload verification status.
- Experiment status.
- Scientific interpretation.
- Known limitations.

Use explicit statuses:

- Pending.
- Running.
- Completed.
- Failed.
- Skipped.
- Screening only.
- Archived to S3.
- Upload pending.
- Upload failed.

Track execution status and archive status separately.

Update the registry after every completed or failed experiment.

Maintain a consolidated comparison table containing results from all architectures and benchmark splits.

Persist the research queue and state continuously.

Never fabricate results.

## 19. RESEARCH PRIORITIES

Use the following initial research priorities, adjusting them based on actual findings:

1. Inspect the repository, hackathon documents, EDA and approved splits.
2. Verify hardware and S3 storage availability.
3. Establish strong classical ML baselines.
4. Implement frozen CORAL and Omni regression.
5. Investigate frozen intermediate representations.
6. Investigate shallow adaptation.
7. Investigate deeper adaptation.
8. Implement standalone RNA GNNs.
9. Compare backbone-only and structural GNNs.
10. Implement CORAL and Omni with GNNs.
11. Investigate biological descriptors and hybrid classical ML.
12. Explore additional foundation models.
13. Investigate cross-assay transfer.
14. Improve promising approaches.
15. Expand generalization evaluation.
16. Investigate ensembles.
17. Perform interpretability and scientific analysis.
18. Identify new research hypotheses and continue experimenting.

Independent tasks may run in parallel where computational resources permit.

Archive each completed model and its artifacts to S3 before starting the next scheduled model.

## 20. CONTINUOUS DELIVERABLES

Continuously maintain the following files:

```text
MODEL/RESULTS/
├── RESEARCH_REPORT.md
├── experiment_registry.csv
├── model_comparison.csv
├── best_models.md
├── scientific_findings.md
├── research_state.json
├── experiment_queue.json
├── s3_artifacts_manifest.json
├── failed_experiments.md
└── figures/
```

The research report must include:

1. Executive summary.
2. Implemented architectures.
3. Completed experiments.
4. Failed experiments and explanations.
5. Best model on primary validation.
6. Performance across generalization protocols.
7. CORAL versus Omni comparison.
8. Frozen versus intermediate representations.
9. Shallow versus deeper adaptation.
10. Models with versus without GNN.
11. Backbone-only versus base-pair GNN.
12. Classical ML versus deep learning.
13. Contribution of external biological information.
14. Cross-assay transfer findings, if available.
15. Interpretability findings.
16. Scientific insights.
17. Limitations.
18. Next research hypotheses.
19. Exact reproducibility commands.
20. Verified S3 locations of all archived experimental artifacts.

Update `MODEL/README.md` to document the implemented architectures and how to reproduce their experiments.

Generate presentation-quality figures for the most valuable scientific findings.

Archive the central reports, registry, research state and artifact manifests to S3 regularly.

## 21. FINAL OPERATING INSTRUCTIONS

Work autonomously.

Keep experimenting and learning from the results.

Use subagents and available GPU resources efficiently.

Do not stop after implementing the initial architectures.

Continue with alternative machine learning, classical ML, deep learning, foundation model adaptation, GNNs, transfer learning, ensembles and interpretability whenever there is a meaningful research hypothesis.

After completing an experiment, save and archive its implementation, model checkpoints, configuration, results and scientific findings to S3.

Verify successful archival before removing local artifacts.

When storage becomes limited, offload large inactive or completed artifacts to S3 and recover them later if required.

Do not unnecessarily redesign infrastructure.

Do not change approved dataset splits.

Do not compromise scientific rigor for higher numerical scores.

Do not perform destructive operations, bypass permissions or modify unrelated files.

If a task requires unavailable permissions or resources, record the blocker and continue with other feasible experiments.

Maintain reproducible and recoverable progress throughout the session.

The objective is not to produce the largest number of files or architectures.

The objective is to discover the strongest scientifically defensible approaches for predicting `rscore`, understand why they work, and demonstrate whether external biological information improves generalization.

Begin by inspecting the repository, hackathon documents, dataset, EDA findings, approved splits, GPU environment and S3 configuration.

Establish the research queue, delegate appropriate independent tasks to subagents, and start actual implementation and training.

Continue the autonomous research loop while meaningful experiments and authorized resources remain available.
