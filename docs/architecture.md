# System Architecture: Dementia-Boost QTL Framework

## 1. Architectural Overview

The code is split into six layers, each with one responsibility: data processing, model definitions, training, metrics and reporting, and plotting, on top of a core layer for seeds, run identity, and file layout.

```mermaid
flowchart TD
    subgraph Core ["Core Layer"]
        REP["Reproducibility Module<br/>(Deterministic Seed Locking across RNGs, PyTorch, cuDNN)"]
        IDN["RunSpec & Hash IDs<br/>(Run Identity: config_id, run_id, Label)"]
        LAY["ResultsLayout<br/>(Where Every Artifact of a Run Lives)"]
    end

    subgraph Data ["Data Engineering Layer"]
        ETL_NIFTI["OasisDataProcessor<br/>(3D NIfTI to 2D Slice Extraction, Fixed Test Cohort, Cross-Validation Folds & Split Manifest)"]
        DS["OasisDataset<br/>(PyTorch Dataset Abstraction, Subject Filter)"]
        DL["OasisDataLoader<br/>(Cohort DataLoader of a Fold, Manifest Check & MinMax Normalization)"]
        CACHE["FeatureCacheManager / CachedEmbeddingDataset<br/>(Backbone Features Extracted Once, Kept in Memory)"]
    end

    subgraph Models ["Model Architectures Layer"]
        FE["LeNetFeatureExtractor<br/>(Convolutional Spatial Backbone)"]
        CH["ClassicalClassifierHead<br/>(Linear Dense Head)"]
        QKH["QiskitQuantumClassifierHead<br/>(Dressed Quantum Network - DQN, on Qiskit Primitives V2)"]
        DC["DementiaClassifier<br/>(Dependency-Injected Orchestrator)"]
        BUILDER["Model Builder<br/>(Weight Loading, Freezing & Swapping)"]
    end

    subgraph Training ["Training & Inference Layer"]
        OPT["build_optimizer / ParameterGroupMonitor<br/>(Named Adam Groups, Circuit Learning Rate, Per-Group Displacement & Gradient Norm)"]
        TR["BaselineTrainer<br/>(Epoch Loops, Loss, Validation, Checkpointing, History Recording)"]
        RUN["train_qiskit_qtl_run / grid<br/>(One Qiskit Run from its Spec, Study Files, Round-Robin Shards, Study Manifest)"]
        FF["FoldFeatureCache<br/>(Each Fold's Backbone and Cached Features)"]
        EV["ModelEvaluator<br/>(Inference, Probabilities, Ground Truths)"]
        CEV["checkpoint_evaluation<br/>(Each Checkpoint on its Fold's Validation Cohort and the Test Cohort)"]
    end

    subgraph Telemetry ["Telemetry & Reporting Layer"]
        LOG["Logger<br/>(Dual Console & Timestamped Logs)"]
        MET["MetricsAnalyzer<br/>(Accuracy, Precision, Recall, F1, AUC, Log Loss, Confusion Matrix, Training History DTOs)"]
        SEL["Selection & Report<br/>(Backbone per Fold on Validation, Comparative Report, Fold Ensemble)"]
        LST["Run Listing & Lookup Table<br/>(Runs Found from Histories, Hash to Configuration, Fold, and Seed)"]
    end

    subgraph Viz ["Visualization Layer"]
        VIS["MetricsVisualizer<br/>(Boxplots, ROC Curves, Confusion Matrices, Loss Curves)"]
        RPL["run_plots<br/>(Plots per Configuration, Run Highlighted on Validation)"]
    end

    Core --> Data
    Core --> Models
    Core --> Training
    Data --> Training
    Models --> Training
    Training --> Telemetry
    Telemetry --> Viz
```

---

## 2. Component Breakdown

### 2.1 Core Layer (`src/dementia_boost/core/`)

- **`reproducibility.py`**: Provides `set_seed(seed: int)`, which seeds Python's `random`, `numpy`, and PyTorch (CPU and CUDA), and sets `torch.backends.cudnn.deterministic = True` with `benchmark = False`.

- **`identity.py`**: The typed run specification `RunSpec`, the `Paradigm` enumeration, and the hash IDs and label derived from a spec (see 2.1.1).

- **`layout.py`**: `ResultsLayout`, the only code that knows where the artifacts of a run are written and read (see 2.1.1).

- **`atomic.py`**: `atomic_path(path)`, a context manager that yields a temporary path next to `path` (named with the process ID) and moves the file into place with `os.replace` only when the write finishes; on an exception the temporary file is removed and `path` is left as it was. Checkpoints, histories, `config.json`, and study manifests are written through it, so a reader never sees a partial file and two processes writing the same file never share a temporary one.

#### 2.1.1 Run identity

A run is not identified by a name, because a name says nothing about its qubits, layers, learning rate, backbone, fold, or split, and two different configurations would collide on disk. Identity is split into three separate things:

- **The specification** (`RunSpec`, a frozen dataclass): the paradigm, the embedding (`embedding`), the Ansatz, which is the variational block (`ansatz`), and re-uploading (section 3.2), the classical head and its width (section 3), qubits and layers, the learning rates, the `StepLR` settings, epochs, batch size, the gradient method, the `backbone_id`, the `split_id` (the cross-validation scheme: test cohort and folds), the `seed`, and the `fold`. Fields that do not apply to a paradigm are `None`, and each paradigm validates that its required fields are set (every run has a fold; a baseline has no quantum fields and no backbone, a head needs its backbone). A head takes the split and the fold of its backbone. The spec is stored in every training history, so it is the source of truth for what a run was.
- **The IDs** (opaque hashes of the spec): `config_id` hashes every field except the run-only fields, the seed, the fold, and the backbone (`RUN_ONLY_FIELDS`), so one configuration has one ID across every fold and seed, each fold with the backbone selected on it; that is the unit a parameter study ranks. `run_id` hashes every field. Both are the first 12 hex characters of a SHA-256 over the canonical JSON of the spec (sorted keys, `None` fields dropped, so adding a new optional field later does not change existing IDs). The `backbone_id` of a head is the `run_id` of the baseline it was built on, which pins its checkpoint and, through it, its split and fold. `split_id` uses the same hash helper. Because the backbone is left out of `config_id`, the ID does not record how the backbones were chosen; a future second rule (for example a median-ranked backbone) needs its own field.
- **The label** (output only): a readable rendering such as `qiskit_qtl | angle | 6q x 4L | lr 0.0001 | fold 2 | seed 3` for one run, without fold and seed for a configuration, for plots and logs. Nothing parses it. Where many configurations are shown together (tables, legends), `compact_label` (`telemetry/catalog.py`) names each one only by the fields that vary within the selection, joined by commas, for example `ansatz trainable_zz, reupload, 6q x 4L`; a default is named explicitly (`ansatz paper`, `qlr = lr`), and two configurations that still read the same get their `config_id` appended.

Defaults are stored in one form: `RunSpec` normalises its fields on construction (`normalize_field`), so the base paper's Ansatz and head and `reupload = false` are stored as `None` and float fields as floats. A spec written with the default spelled out therefore has the same IDs as one that leaves it unset, and a filter value such as `quantum_lr=1e-2` matches the stored `0.01`.

No code recovers configuration from a file name. The trainer refuses a spec that disagrees with its optimizer's learning rate, its loader's batch size, or its `StepLR` settings, so an ID never names a configuration that did not run. Details that do not define a run (devices, evaluation cadence) are stored as non-hashed extras in the history.

`ResultsLayout` turns a spec into paths under `data/results`:

```
checkpoints/<paradigm>/<config_id>/fold_<i>/seed_<n>.pt
histories/<paradigm>/<config_id>/fold_<i>/seed_<n>.json   the history, which carries the full spec
histories/<paradigm>/<config_id>/config.json              the configuration (spec without seed, fold, backbone; label)
metrics/<paradigm>/<config_id>/{val,test}_results.json    the runs of every fold (section 5)
plots/<paradigm>/<config_id>/
studies/<name>.json                                        the manifest of a parameter study (section 4.2)
```

The runs of one configuration share its directory, one subdirectory per fold, and a changed configuration gets its own, so runs never collide and the "skip a finished run" check (`ResultsLayout.is_done`) cannot skip a run whose configuration changed. `is_done` only checks that the checkpoint exists, which is safe because the checkpoint is written atomically (`atomic_path`) after the last epoch: a process killed during training or during the save leaves no checkpoint, and the run is trained again from the start. `config.json` holds the same fields `config_id` hashes, so writing it again for another fold or seed leaves it unchanged, while a different spec under the same ID is refused (a hash collision is detected, not merged). Runs are found by reading the histories (`telemetry/run_listing.py`), and a history that is not at the path its own spec gives is refused.

Because IDs are hashes, `uv run scripts/list_runs.py` gives the lookup: one row per configuration (label, split, run count, folds, seeds), one row per run with its fold and seed with `--runs`, the full spec and file paths of any ID prefix with `--find`, and a CSV with `--csv`; `--study` and `--where` narrow it like every analysis tool (section 5). It is rebuilt from the histories on every call.

### 2.2 Data Engineering Layer (`src/dementia_boost/data/`)

The data pipeline prevents patient-level leakage across longitudinal MRI sessions. Subjects (patients) are split into a fixed test cohort and k cross-validation folds of the other subjects (the dev subjects), and every visit of a subject stays with its subject. Fold i has three cohorts:

- **`train`**: every dev subject outside fold i; fits the models.
- **`val`**: the subjects of fold i; evaluated every epoch for the loss curves, and the only cohort used to choose between models (fold i's backbone, and, averaged over the folds, the ranking of configurations).
- **`test`**: the same for every fold; never seen during training or selection, evaluated afterwards once per saved checkpoint, and only reported.

Every dev subject validates in exactly one fold, except the subjects pinned to training, which train in every fold. Fully independent random splits were not used, because the test cohort would change and test subjects would enter training.

The components that enforce this:

- **`subject_ids.py`**: One canonical subject ID form (`OAS2_NNNN`, uppercase, trimmed), kept apart from the visit ID (`OAS2_NNNN_MRk`, one exam of a subject). It maps diagnostic groups to labels case-insensitively, raises on a subject with conflicting groups, and validates the manual train and test overrides (unknown IDs, visit IDs, and IDs in both lists are rejected).

- **`split.py` (`split_folds`)**: A pure function from labelled subjects, the number of folds, the test ratio, a seed, and the overrides to a `FoldSplit` (the sorted test cohort, the sorted validation subjects of each fold, and the subjects pinned to training; `fold(i)` gives fold i's train, val, and test cohorts). It sorts the IDs before drawing and uses its own `random.Random(seed)`, so the same input gives the same split in every process and on every machine, and it never reads or reseeds global RNG state. Order of operations: overrides are fixed first, then the test cohort is drawn (default 30% of each class, counting the subjects pinned to test), then each class's remaining subjects that are not pinned to training are shuffled with the same generator and dealt round-robin into the folds, the deal continuing across classes, so fold sizes and each class's count per fold differ by at most one. The test draw is the one the earlier three-way split made, so the same arguments give the same test cohort. It raises if a fold's train, val, or test cohort would lack one of the classes. The module imports only the standard library, so a test can load it alone in a fresh process to check it across string hash seeds.

- **`data_processor.py` (`OasisDataProcessor`)**: Scans the raw volumes (header only, checking that each is 3D), excludes the subjects that cannot be used, splits the rest with `split_folds`, extracts the central 2D axial slice of every volume, and serializes the tensors (`.pt`): the test subjects' to `test/`, every other subject's to `dev/`, so a subject's files sit in one directory whatever its fold. Subjects left out are recorded with a reason: no raw data, no row in the metadata CSV, no readable 3D volume, or the `Converted` group. The whole layout is first written to a staging directory; only when every file was written does the processor replace the `.pt` files of `dev/` and `test/` (other files in those directories are never touched) and write the manifest. An interrupted run therefore leaves the previous layout intact. Running the ETL again is safe, and the same arguments reproduce the same files byte for byte.

- **`split_manifest.py`**: Writes and reads `split_manifest.json` (atomically, without timestamps). It records per subject its directory (`dev` or `test`), its validation fold (null for test and for subjects pinned to training), its label, and its file count; the validation subjects of each fold; the excluded subjects with reasons; the skipped raw files; the seed, test ratio, number of folds, and manual overrides; and the subject count, file count, and class balance of `dev`, `test`, and each fold's validation cohort. `split_id` is a short hash of the test cohort and the fold assignment only, so it changes when and only when a subject changes cohort or fold; every fold shares it. `fold_split_of` rebuilds the `FoldSplit` from a manifest.

- **`split_guards.py` (`verify_split_layout`)**: Compares `dev/` and `test/` with the manifest and checks the folds, raising one `SplitIntegrityError` naming the offending subjects if a subject is in both directories, a file sits in a directory the manifest does not assign to its subject, a subject has more or fewer files than recorded, a subject validates in two folds, a fold lists a test subject, or a fold's train, val, or test cohort holds a single class. The processor runs it after writing, and the data loader runs it before returning any loader.

- **`cohort_audit.py`**: Read-only helpers that list the subjects of a directory from the file names and report subjects shared between directories. `scripts/audit_cohorts.py` prints that report for `dev/` and `test/`, runs the guard, and exits with status 1 on a leak or a mismatch.

- **`dataset.py`**:

  - `OasisDataset`: Loads serialized `.pt` image-label pairs, listing the files in sorted order so sample order does not depend on the filesystem, optionally only the files of given subjects.

- **`data_loader.py`**:
  - `OasisDataLoader`: Factory creating PyTorch `DataLoader` instances over the processed NIfTI slice tensors: `get_data_loader("train" | "val", fold)` reads the fold's subjects from `dev/`, `get_data_loader("test")` reads `test/`; `get_subject_ids` lists the subject of every slice in the same order; `evaluation_loaders(fold)` and `evaluation_subjects(fold)` give a fold's validation cohort and the test cohort together. Only the training loader shuffles, unless `shuffle` says otherwise (the feature extraction reads the training cohort unshuffled, section 4). It verifies the layout and the folds against the manifest before returning a loader.
  - `MinMaxNormalize`: Per-sample min-max scaling to `[0.0, 1.0]`.

- **`embedding_cache.py`**:
  - `CachedEmbeddingDataset`: In-memory dataset of pre-extracted feature tensors and labels.
  - `FeatureCacheManager`: Extracts the backbone features once, caches them on disk, and builds in-memory `DataLoader`s for transfer learning.

```mermaid
flowchart LR
    subgraph RawData ["Raw OASIS-II Data"]
        NIFTI_FILES["3D NIfTI / HDR Volumes"]
    end

    subgraph SplitLogic ["Patient-Level Leakage Prevention"]
        EXCLUDE["Exclude Unusable Subjects<br/>(Reason Recorded)"]
        SUBJ_SPLIT["split_folds<br/>(Sorted IDs, Local RNG, Overrides, Stratified Test Cohort and k Folds)"]
    end

    subgraph Pipelines ["Processing Pipelines"]
        NIFTI_PIPE["OasisDataProcessor<br/>- Middle Axial Slice Extraction<br/>- Staging Directory, then Publish to dev/ and test/<br/>- Serialized .pt (Tensor, Label)"]
        MANIFEST["split_manifest.json<br/>(Directories, Folds, Exclusions, split_id)"]
    end

    subgraph Loaders ["DataLoader Factory"]
        GUARD["verify_split_layout<br/>(Files vs Manifest, Fold Checks)"]
        TRANSFORMS["Transform Pipeline<br/>- Resize (128, 128)<br/>- MinMaxNormalize<br/>- Normalize Mean/Std"]
        LOADER["OasisDataLoader<br/>(A Fold's Subjects, Batching, Shuffling, Device Pinning)"]
    end

    NIFTI_FILES --> EXCLUDE
    EXCLUDE --> SUBJ_SPLIT
    SUBJ_SPLIT --> NIFTI_PIPE
    NIFTI_PIPE --> MANIFEST
    NIFTI_PIPE --> GUARD
    MANIFEST --> GUARD
    GUARD --> TRANSFORMS
    TRANSFORMS --> LOADER
```

---

## 3. Models and the Dressed Quantum Network (DQN)

Models are assembled by dependency injection: `DementiaClassifier` holds a `LeNetFeatureExtractor` backbone and a head, either a classical dense head or a variational quantum head.

```mermaid
flowchart TD
    INPUT["Input MRI Tensor<br/>(Batch, 1, 128, 128)"]

    subgraph Backbone ["LeNetFeatureExtractor (Backbone)"]
        C1["Conv2D(1 -> 8, k=4, s=2) + ReLU + MaxPool(2x2, s=1)"]
        C2["Conv2D(8 -> 16, k=8, s=2) + ReLU + MaxPool(2x2, s=1)"]
        C3["Conv2D(16 -> 32, k=8, s=2) + ReLU + MaxPool(2x2, s=1)"]
        C4["Conv2D(32 -> 64, k=4, s=1) + ReLU"]
        FMAP["Output Feature Map<br/>(Batch, 64, 6, 6) = 2304 features"]
    end

    INPUT --> C1 --> C2 --> C3 --> C4 --> FMAP

    subgraph ClassicalHead ["Option A: ClassicalClassifierHead (CTL, head paper)"]
        FLAT_C["Flatten -> 2304"]
        D1["Linear(2304 -> 5) + Dropout(0.5) + ReLU"]
        D2["Linear(5 -> 1)"]
        SIG["Optional Sigmoid / Logit"]
        FLAT_C --> D1 --> D2 --> SIG
    end

    subgraph ControlHead ["Option A': TanhBottleneckHead (CTL, head tanh_bottleneck)"]
        FLAT_T["Flatten -> 2304"]
        PRE_T["Linear(2304 -> 6)"]
        SCALE_T["tanh(x) * (pi / 2), no dropout"]
        POST_T["Linear(6 -> 1)"]
        FLAT_T --> PRE_T --> SCALE_T --> POST_T
    end

    subgraph QuantumHead ["Option B: Quantum Head (QiskitQuantumClassifierHead)"]
        FLAT_Q["Flatten -> 2304"]
        PRE["Pre-Net: Linear(2304 -> n_qubits)"]
        SCALE["Angle Scaling: tanh(x) * (pi / 2)"]

        subgraph VQC ["Variational Quantum Circuit"]
            ENC["Embedding (section 3.2)<br/>default angle: H, then RZ(inputs) on all qubits"]
            subgraph Repetitions ["Variational block, layers 1 to n_layers (default: 4)"]
                RZ1["RZ(theta)"]
                CNOT["CNOT ring: i -> (i+1) mod n"]
                RZ2["RZ(gamma)"]
                CRY["CRY ring: (i+1) mod n -> i, angle beta"]
                RZ1 --> CNOT --> RZ2 --> CRY
            end
            MEAS["Expectation Values: <Z> on all qubits"]
            ENC --> Repetitions --> MEAS
        end

        POST["Post-Net: Linear(n_qubits -> 1)"]

        FLAT_Q --> PRE --> SCALE --> ENC
        MEAS --> POST
    end

    FMAP -.-> ClassicalHead
    FMAP -.-> ControlHead
    FMAP -.-> QuantumHead
```

**Classical heads.** The classical transfer-learning head is chosen by the `head` field of the run specification, from the registry in `classical_cnn/heads.py` (`CLASSICAL_HEADS`). `paper` (the default, stored as `None`) is the base paper's head. `tanh_bottleneck` is a control that is not in the paper: the quantum head with the circuit removed, so its post-net reads the six scaled pre-net values instead of the six expectation values. Against the paper's head it changes the width (5 to 6), the activation (ReLU to bounded `tanh`), and drops the dropout; against the quantum head it changes only the circuit. Comparing the three tells whether a difference between the quantum head and the paper's head comes from the circuit or from the classical layers around it. `hidden_features` sets the hidden width of either head (`None` is the head's own default, 5 or 6). Both fields apply to CTL specs only; `classical_head_for` builds the head a spec describes, for training and for evaluation.

### 3.1 Mathematical Formulation of the Dressed Quantum Network (DQN)

1. **Classical Feature Extraction**:
   $$z_{\text{raw}} = f_{\text{backbone}}(x) \in \mathbb{R}^{2304}$$

2. **Pre-Net Dimensionality Reduction & Angle Mapping**, with $n$ = `n_qubits`:
   $$\tilde{z} = \tanh(W_{\text{pre}} z_{\text{raw}} + b_{\text{pre}}) \cdot \frac{\pi}{2} \in \left[-\frac{\pi}{2}, \frac{\pi}{2}\right]^{n}$$

3. **Embedding**: the scaled features are loaded into a state $|\psi_e(\tilde{z})\rangle$ by the embedding $e$ (section 3.2). The default is the angle embedding, `angle`:
   $$|\psi_{\text{angle}}(\tilde{z})\rangle = \bigotimes_{i=1}^{n} R_z(\tilde{z}_i)\, H\, |0\rangle = \bigotimes_{i=1}^{n} \tfrac{1}{\sqrt{2}}\left(e^{-i\tilde{z}_i/2}|0\rangle + e^{i\tilde{z}_i/2}|1\rangle\right)$$

4. **Ansatz (variational block)**, the base paper's, `paper`; the same for every embedding. Layer $l = 1, \dots, L$ has weights $\theta_{l,i}, \gamma_{l,i}, \beta_{l,i}$ (the three vectors of the flat weight, in that order):
   $$V_l = \Big[\prod_{i=0}^{n-1} \mathrm{CRY}_{(i+1) \bmod n \to i}(\beta_{l,i})\Big] \Big[\bigotimes_{i} R_z(\gamma_{l,i})\Big] \Big[\prod_{i=0}^{n-1} \mathrm{CNOT}_{i \to (i+1) \bmod n}\Big] \Big[\bigotimes_{i} R_z(\theta_{l,i})\Big], \qquad |\phi_{\theta}(\tilde{z})\rangle = V_L \cdots V_1\, |\psi_e(\tilde{z})\rangle$$
   Each product over $i$ is applied in increasing $i$ (the CNOT and CRY rings do not commute), and $\mathrm{CRY}_{c \to t}(\beta)$ rotates qubit $t$ about $y$ by $\beta$ when qubit $c$ is $|1\rangle$. There are $3Ln$ weights (72 at $n = 6$, $L = 4$), initialised uniformly in $[-\pi, \pi]$.

5. **Measurement**:
   $$\langle Z_i \rangle = \langle \phi_\theta(\tilde{z}) | Z_i | \phi_\theta(\tilde{z}) \rangle \in [-1, 1]$$

6. **Post-Net Classification Logit**:
   $$\hat{y}_{\text{logit}} = W_{\text{post}} \begin{bmatrix} \langle Z_1 \rangle \\ \vdots \\ \langle Z_n \rangle \end{bmatrix} + b_{\text{post}}$$

> [!IMPORTANT]
> **The Hadamard layer is not in the paper's figure.** Starting from $|0\rangle^{\otimes n}$, the gate sequence of Bhowmik et al. (2025) (RZ, CNOT, CRY) never leaves the set of states equal to $|0\rangle^{\otimes n}$ up to a global phase: RZ only adds a phase, CNOT fixes the state, and CRY never fires because its control stays in $|0\rangle$. Every $\langle Z_i\rangle$ would then be 1 for all inputs and weights, the pre-net and circuit weights would get zero gradient, and the head would only learn a bias. Preparing each qubit in $|+\rangle$ first turns the embedding angle into a relative phase, so the output depends on the inputs and the weights. Regression tests over every registered embedding and block fail if any $\langle Z_i\rangle$ becomes constant or the gradients vanish.

### 3.2 Embeddings (Feature Maps)

The embedding is the `embedding` field of the run specification, so each embedding is its own configuration with its own `config_id`; `angle` is the default. Section 3.3 shows how the embeddings are executed.

- **`angle` (angle embedding, formula in 3.1).** Each qubit sits on the equator of the Bloch sphere at azimuth $\tilde{z}_i$. A product state, so the embedding creates no correlation between features. $n$ angles.

- **`rx`.** Every qubit is rotated about $x$ from $|0\rangle$, with no Hadamard:
  $$|\psi_{\text{rx}}(\tilde{z})\rangle = \bigotimes_{i=1}^{n} R_x(\tilde{z}_i)\, |0\rangle = \bigotimes_{i=1}^{n} \left(\cos\tfrac{\tilde{z}_i}{2}|0\rangle - i \sin\tfrac{\tilde{z}_i}{2}|1\rangle\right)$$
  The feature sets the polar angle of each qubit, so $\langle Z_i\rangle = \cos\tilde{z}_i$ before the variational block. Also a product state. $n$ angles.

- **`zz_feature_map`.** The ZZ feature map of Havlicek et al. as implemented by Qiskit's `ZZFeatureMap` (full entanglement, 2 repetitions). One repetition applies Hadamards, a phase on every qubit, and a $ZZ$ phase on every pair, with the pair angle a product of two features:
  $$U_{\Phi}(\tilde{z}) = \exp\Big(-i \sum_{(i,j)\in E} (\pi - \tilde{z}_i)(\pi - \tilde{z}_j)\, Z_i Z_j\Big)\, \exp\Big(-i \sum_{i} \tilde{z}_i Z_i\Big), \qquad |\psi_{\text{zz}}(\tilde{z})\rangle = \big(U_{\Phi}(\tilde{z})\, H^{\otimes n}\big)^{2} |0\rangle^{\otimes n}$$
  with $E$ every pair $i < j$ (15 pairs at $n = 6$). In gates, $\exp(-i \tilde{z}_i Z_i) = R_z(2\tilde{z}_i)$ and $\exp(-i \phi\, Z_i Z_j) = R_{zz}(2\phi)$, so the angles are $2\tilde{z}_i$ and $2(\pi - \tilde{z}_i)(\pi - \tilde{z}_j)$: $n + n(n-1)/2 = 21$ angles. Qiskit writes the same gates as $P$ and CNOT, $P$, CNOT; they differ from $R_z$ and $R_{zz}$ only by a global phase, so every $\langle Z_i\rangle$ is identical (checked numerically against `ZZFeatureMap`: state fidelity 1). The state is entangled, and each pair of features enters through a product term. The pair angles reach about $2(3\pi/2)^2 \approx 45$ rad, so the map is a very sensitive function of the inputs.

- **`zz_feature_map_linear`.** The same map with $E = \{(i, i+1)\}$, nearest neighbours only: 5 pairs and $n + (n-1) = 11$ angles at $n = 6$.

**Ansätze (variational blocks) and data re-uploading.** The Ansatz after the embedding is chosen the same way, by the `ansatz` field of the run specification, from the registry of variational blocks in `qiskit_blocks.py` (the code calls each entry a block). One layer $V_l$ of each block, with every weight drawn uniformly in $[-\pi, \pi]$ at initialisation:

- **`paper`** (the default, the base paper's Ansatz): the block of section 3.1, $3n$ weights per layer.
- **`hardware_efficient_linear`, `hardware_efficient_ring`, `hardware_efficient_full`**: $V_l = \big[\prod_{(i,j) \in E} \mathrm{CNOT}_{i \to j}\big] \bigotimes_i R_z(\phi_{l,i})\, R_y(\theta_{l,i})$, with $E$ the pairs $(i, i+1)$ (linear, $n-1$ CNOTs), those plus $(n-1, 0)$ (ring, $n$ CNOTs), or every $i < j$ (full, $n(n-1)/2$ CNOTs). $2n$ weights per layer.
- **`strongly_entangling`** (Schuld et al., 2020; PennyLane's `StronglyEntanglingLayers`): $V_l = \big[\prod_i \mathrm{CNOT}_{i \to (i + r_l) \bmod n}\big] \bigotimes_i R_z(\omega_{l,i})\, R_y(\theta_{l,i})\, R_z(\phi_{l,i})$ with range $r_l = (l \bmod (n-1)) + 1$. $3n$ weights per layer, the same count as `paper`.
- **`trainable_zz`**: $V_l = \bigotimes_i R_x(\alpha_{l,i}) \prod_{i=0}^{n-2} R_{zz}(w_{l,i})_{i,i+1}$, the coupling of the ZZ feature map with trained instead of input-dependent angles, followed by $R_x$ rotations that mix the basis states the couplings only give phases to. $2n - 1$ weights per layer.

Data re-uploading (the `reupload` field) applies the whole embedding again before every layer instead of once:
$$|\psi(\tilde{z})\rangle = V_L\, S(\tilde{z})\, \cdots\, V_2\, S(\tilde{z})\, V_1\, S(\tilde{z})\, |0\rangle^{\otimes n},$$
where $S$ is the embedding (with `angle`, the Hadamard layer is repeated too) and $V_l$ a layer of the block. The same input angles are reused, so the number of inputs and of circuit weights does not change. With a single upload each feature enters through one rotation, so $\langle Z_i\rangle$ is a trigonometric polynomial of degree 1 in each $\tilde{z}_j$; $L$ uploads allow degree $L$ (for `angle` and `rx`). The default values, the `paper` Ansatz and no re-uploading, are stored as `None` in the specification, so naming them gives the same `config_id` as leaving them out.

### 3.3 Qiskit Execution Path

`QiskitQuantumClassifierHead` runs the circuit through Qiskit Primitives V2, hand-written against `BaseEstimatorV2` with no `qiskit-machine-learning` dependency. Qiskit is the only quantum framework, because the hardware and noise studies need it; an earlier PennyLane version of the head, trained with exact gradients, gave the same means and was removed.

```mermaid
flowchart LR
    HEAD["QiskitQuantumClassifierHead<br/>(pre-net, angle scaling, post-net)"]
    LAYER["QiskitQuantumLayer<br/>(flat weights, SPSA step and seeded generator)"]
    FN["Autograd Function<br/>(forward: 1 PUB, backward: 1 PUB)"]
    RUN["QiskitExpectationRunner<br/>(circuit, observables, parameter order)"]
    EST["BaseEstimatorV2<br/>(default: Aer EstimatorV2, state-vector, noiseless)"]

    HEAD --> LAYER --> FN --> RUN --> EST
```

- **`qiskit_embeddings.py`**: The registry of embeddings (section 3.2). Each entry has a PyTorch angle function from $\tilde{z}$ to the gate angles, the number of angles, and the gates that consume them, one circuit parameter per angle. Computing the angles outside the circuit keeps every circuit parameter a plain input column (no products of run-time parameters in the simulator), and autograd differentiates the angle function exactly back to the pre-net. The head applies the angle function after the $\tanh$ scaling, so `QiskitQuantumLayer` only sees the angle columns.
- **`qiskit_blocks.py`**: The registry of variational blocks (section 3.2). Each entry creates its weight `ParameterVector`s, in the order of the layer's flat weight tensor, and appends one layer of gates. The default `paper` block keeps its weights laid out as `[theta, gamma, beta]`, which saved checkpoints rely on.
- **`qiskit_circuit.py` (`build_qiskit_ansatz`)**: Builds the `QuantumCircuit` (the chosen embedding followed by `n_layers` layers of the chosen variational block, with the embedding repeated before every layer when re-uploading), the input and weight `ParameterVector`s, and the per-qubit Pauli-Z `SparsePauliOp` observables. Pauli strings are reversed relative to the qubit index because Qiskit orders them from the most significant qubit.
- **`qiskit_runner.py`**: `QiskitExpectationRunner` owns only "circuit, observables, parameter batch in, expectation values out". Each call is one broadcast PUB with parameters shaped `(N, 1, P)` and observables shaped `(1, n_qubits)`, so every state is evolved once and all expectation values are read from it. `resolve_qiskit_estimator` returns an injected estimator or, by default, Aer's `EstimatorV2` on the state-vector method with no noise model attached. `StatevectorEstimator` is the slower reference implementation and is injected explicitly where a reference is wanted, such as unit tests. Controlled rotations (`cry`, `crz`, `cp`) are decomposed once at construction, because qiskit-aer 0.17.2 evaluates them wrongly when their angle is bound at run time.
- **`qiskit_layer.py`**: `QiskitQuantumLayer` holds the flat weight vector, in the order of the block's weight vectors (`[theta, gamma, beta]` for `paper`), and a custom `torch.autograd.Function`. The backward pass is a loss-level SPSA estimate: one Rademacher direction per sample is shared by all outputs by folding the upstream gradient into the finite difference, which costs one PUB of `2 * Batch` states. The directions come from a generator seeded with the run seed, so a seed reproduces its gradient noise. Exact parameter-shift is avoided because it needs 204 shifted circuits per sample at the default 6-qubit, 4-layer depth.
- **`qiskit_heads.py` & `builder.py`**: Accept an optional `estimator` (and, on the head, `spsa_epsilon` and `seed`), so the backend is configuration rather than code.
- **`training/qiskit_run.py`**: `build_qiskit_qtl_spec(seed, backbone, **fields)` builds the reference configuration (6 qubits, 4 layers, the base paper's hyperparameters, loss-level SPSA) with any field replaced by name, and `train_qiskit_qtl_run(spec, ...)` seeds the run, builds the head from the spec (qubits, layers, embedding, Ansatz, re-uploading, SPSA step), trains it, and saves the full classifier. The training script and the study runner (section 4.2) both train through it. `resolve_qiskit_estimator(max_threads=N)` limits the default Aer estimator to N threads (`max_parallel_threads`).
- **`train_qiskit_qtl_multiseed.py`**: The reference sweep at 6 qubits and 4 layers; takes `--quantum_lr` for the circuit weights (section 4.1). Records the gradient method and SPSA step in each run's spec (they change the maths, so they are part of the configuration ID) and the estimator class as a non-hashed extra in the history.

### 3.4 Trainability Diagnostic (`src/dementia_boost/analysis/`)

`trainability.py` measures a circuit at initialisation, without training, so circuits can be compared before any run: weights uniform in $[-\pi, \pi]$ and scaled features uniform in $[-\pi/2, \pi/2]$, as at the start of training, simulated exactly on the default estimator. Two costs are read from the expectation values, the global $C_g = \frac{1}{n}\sum_i \langle Z_i\rangle$ and the local $C_l = \langle Z_0\rangle$, because barren-plateau results differ between global and local costs. Per circuit and qubit count it reports:

- the input spread: the smallest per-qubit standard deviation of $\langle Z_i\rangle$ across inputs at fixed weights, averaged over weight draws (zero for a constant circuit);
- the input sensitivity: the root mean square of $\partial C / \partial \tilde{z}_j$;
- the weight-gradient scale, the root mean square of $\partial C / \partial w_k$, and its variance across random initialisations, averaged over the weights, the usual barren-plateau measure when plotted against the qubit count;
- the number of input angles and weights, whose sum is the dimension that SPSA perturbs.

Derivatives are central differences (step $10^{-4}$) on the exact simulation, every shifted circuit in one batched estimator call; CRY has no two-term parameter-shift rule, so one method serves every block. `scripts/analysis/trainability.py` runs every block with the `angle` embedding, with and without re-uploading, and every embedding with the `paper` block, at 4, 6, 8, and 10 qubits, and writes `data/results/diagnostics/trainability.json`.

---

## 4. Transfer Learning Pipeline

Everything below happens once per fold. The baseline is trained first (100 seeds per fold, `train_baseline.py`); its runs of fold i are evaluated, and the one best on fold i's validation cohort becomes fold i's backbone. CTL and the quantum head of fold i are then built on that frozen backbone through `builder.py` (20 seeds per fold). Every run trains on its fold's `train` cohort and is monitored on its fold's `val` cohort. The `test` cohort appears only in the evaluation step, and nothing is chosen with it:

```mermaid
sequenceDiagram
    autonumber
    participant D as OASIS-II Dataset (fold i train / val, shared test)
    participant Base as Classical Baseline CNN
    participant Eval as checkpoint_evaluation
    participant Sel as Selection (validation only)
    participant Cache as FoldFeatureCache
    participant CTL as Classical Transfer Learning (CTL)
    participant QTL as Quantum Transfer Learning (QTL)

    Note over Base: Step 1: Train End-to-End Baselines on every fold
    D->>Base: Train LeNet Feature Extractor + Classical Dense Head on fold i train, monitor on fold i val
    Base-->>Base: Save last-epoch weights (checkpoints/baseline/config_id/fold_i/seed_n.pt)

    Note over Eval,Sel: Step 2: Evaluate Every Checkpoint, Select each Fold's Backbone on Validation
    Base->>Eval: Evaluate each baseline checkpoint on its fold's val and on test
    Eval-->>Sel: Validation metrics of every fold (metrics/baseline/config_id/val_results.json)
    Eval-->>Eval: Test metrics (test_results.json), reported only
    Sel-->>Base: Per fold, the run with the best validation AUC-ROC (then F1, then lowest log loss); its run_id becomes the backbone_id of the fold's heads

    Note over Cache: Step 3: Extract & Cache the Embeddings of each Fold
    Base->>Cache: Load fold i's backbone weights & Freeze parameters
    D->>Cache: Extract fold i train & val spatial embeddings (2304-dim)
    Cache-->>Cache: Keep the features in memory, once per fold and process

    Note over CTL,QTL: Step 4: Train the Heads on the Cached Features
    Cache->>CTL: Stream in-memory feature batches (seeds 0..19 per fold)
    CTL->>CTL: Initialize Dense Head (Glorot Uniform) & Train directly on embeddings
    CTL-->>Base: Assemble full DementiaClassifier and save checkpoint

    Cache->>QTL: Stream in-memory feature batches (seeds 0..19 per fold)
    QTL->>QTL: Optimize Dressed Quantum Network (Pre-Net + VQC + Post-Net)
    QTL-->>Base: Assemble full DementiaClassifier and save checkpoint

    Note over Eval: Step 5: Evaluate CTL and QTL checkpoints on their fold's val and on test, then report
```

`training/fold_features.py` (`FoldFeatureCache`) does steps 2 and 3 for the training scripts and the study runner: `backbone(fold)` selects the fold's backbone and refuses one trained on another split than the one on disk, and `get(fold)` loads it and extracts the fold's training and validation features once per process, so every run of the fold reuses them. The features are extracted in sorted file order and shuffled only by the heads' training loaders, after the run's seed is set, so a run's batches depend on its seed and not on what the process ran before or on the sharding. Every training script takes `--shard i/k` over its list of (fold, seed) runs, as the study runner does (section 4.2).

The number of seeds follows from the folds: 20 seeds on 5 folds give a configuration 100 runs, as many as the earlier 100 seeds on one split, with the same cost and seed noise, and its mean averages over five validation cohorts instead of one. Baselines keep 100 seeds per fold, because they only select each fold's backbone.

### 4.1 Optimizer, Learning Rates, and Per-Group Instrumentation

Every paradigm trains with Adam and one `StepLR`, both built from the run specification by `training/optimization.py` (`build_optimizer`, `build_scheduler`). The optimizer has named parameter groups: the quantum head names three (`parameter_groups` on `QiskitQuantumClassifierHead`), any other model is one group, `model`.

| Group | Parameters (6 qubits, 4 layers) | Learning rate |
| :-- | :-- | :-- |
| `pre_net` | `Linear(2304 -> 6)`, 13,830 | `lr` |
| `circuit` | the flat circuit weight, 72, initialised in $[-\pi, \pi]$ | `quantum_lr`, or `lr` when unset |
| `post_net` | `Linear(6 -> 1)`, 7 | `lr` |
| `model` (baseline, CTL) | every trainable parameter | `lr` |

Adam moves each weight by about the learning rate per step at most, whatever the scale of its gradient, and less when the gradient is noisy (the circuit's SPSA estimate). At the default `lr = 1e-4`, 11 steps per epoch (698 training slices in batches of 64 in the earlier single split; a fold's training cohort is of the same order), and `StepLR` with $\gamma = 0.75$ every 10 epochs, a weight can therefore move by at most about $11 \cdot 10 \cdot 10^{-4} \sum_{k \ge 0} 0.75^k \approx 0.044$ rad over 100 epochs, small next to the $[-\pi, \pi]$ range of the initial circuit weights. A separate `quantum_lr` is the way to let the circuit move further while the classical layers keep the paper's rate. The one `StepLR` decays every group by the same factor, each from its own base rate. Adam keeps its state per parameter, so with `quantum_lr` unset the three groups train exactly as one group would; an explicit `quantum_lr` is part of the configuration ID even when it equals `lr`.

The trainer checks every group's rate against the specification (`quantum_lr` for `circuit`, `lr` for the others) and refuses a specification with a `quantum_lr` but no circuit group, so an ID never names a rate that did not run.

Every epoch of a history records, per group (`EpochRecord.groups`, a `GroupRecord` each):

- `lr`: the group's learning rate during the epoch;
- `displacement_rms` and `displacement_max`: the root mean square and the largest absolute value of the change of the group's weights since the start of training, at the end of the epoch (radians for the circuit);
- `grad_norm_mean`: the L2 norm of the group's gradient as the optimizer received it, averaged over the epoch's steps (for the circuit, the SPSA estimate).

`ParameterGroupMonitor` (`training/instrumentation.py`) copies the weights when training starts and reads the gradients after every backward pass. The cost is one copy of the trainable weights and one norm per group and step. The measurements show whether the circuit weights leave their initialisation at a given rate, and for a classical head, a group whose gradient stays at zero is a layer that no longer learns (for example a ReLU layer whose units are all off).

### 4.2 Parameter Studies and Sharding

A parameter study trains many configurations of the Qiskit head. It is a TOML file under `configs/studies/`, committed with the code, so every stage of the search is reproducible from configuration and reviewable. `training/grid.py` reads it and `scripts/training/run_study.py` runs it (usage in the README).

```toml
name = "lr_search"
seeds = [0, 20]                       # half-open: seeds 0 to 19 in every cell and fold
folds = [0, 1, 2, 3, 4]               # optional; every fold of the split if left out

[fixed]                               # fields shared by every cell
n_qubits = 6

[[grid]]                              # one factorial; several tables are a union
quantum_lr = [1e-4, 1e-3, 1e-2]
```

- **Validation before training.** `load_study` checks the structure: only `name`, `seeds`, `folds`, `[fixed]`, and `[[grid]]` at the top; a name usable as a file name; `folds`, when given, a non-empty list of distinct fold numbers; table keys that are `RunSpec` fields other than `paradigm`, `seed`, `fold`, `split_id`, and `backbone_id`, which come from the seed range, the folds, and each fold's selected backbone; non-empty axes; no field both fixed and varied. `expand` checks the values: every fold the study names must exist, and each cell must be a valid Qiskit QTL spec, name a registered embedding and Ansatz, and differ in configuration from every other cell. Every error is a `StudyError` raised before any run trains.
- **Runs.** A cell is one combination of the values of a `[[grid]]` table (a study without tables is one cell). `expand(study, backbones)` builds each run with `build_qiskit_qtl_spec` on its fold's backbone, so unset fields keep the reference values, in a fixed order: tables in file order, cells in factorial order (the last key varies fastest), then folds and seeds ascending. Every process therefore computes the same list. Seeds 0 to 19 of a cell have the same `run_id`s as seeds 0 to 19 of a later sweep of that cell with more seeds on the same backbones, so a longer sweep reuses the search runs.
- **Shards.** `shard(specs, i, k)` gives process i every k-th run of the list (`specs[i::k]`), so the k shards are disjoint, together hold every run, and each gets a share of every cell, which balances the time when cells differ in cost (for example 10 qubits against 4). A static assignment was chosen over processes claiming runs through lock files, because processes are expected to be killed (server restarts): a shard restarted with the same `i/k` skips its finished runs through `is_done` (`run_pending`), and there are no stale locks to clean up. The cost is that all shards running at the same time must use the same k, and a slow shard is not helped by the others. Restarting later with another k is correct, since finished runs are skipped either way.
- **Processes.** Each process sets one thread for PyTorch and for Aer by default (`--threads`), so k processes run on k cores without oversubscription, extracts each fold's features once and only for the folds its shard has runs of (`FoldFeatureCache`, section 4), and builds the loaders per run at the run's batch size. Log files are named after the study and the shard.
- **Study manifest.** `data/results/studies/<name>.json` (`write_study_manifest`, written atomically when a shard starts) records the study name, the file's text and hash, the `split_id`, the folds and each fold's backbone `run_id`, the seed range, and per cell its `config_id` and the values its table varies, so analysis can select a study's configurations without long ID lists (`--study`, read by `read_study_manifest` in `telemetry/catalog.py`, section 5). An identical manifest is left as it is (every shard writes it); a different study file or other backbones under an existing name raise `StudyCollisionError`.
- **Dry run.** `--dry-run` writes nothing and prints the cells with the runs done, the runs each shard still has to train with a time estimate (the median summed `duration_s` of finished runs of the cell, or of the study), and the configurations the study shares with other recorded studies (`overlapping_studies`). Shards of two such studies running at the same time would train the shared runs twice; that is safe, since the checkpoint write is atomic, but wastes time.

**Search protocol.** A full factorial over every field is far too large, so the parameter search runs in stages, each a study file, each written after the previous stage's results: the circuit learning rate on the reference circuit first, then the circuits (embedding, Ansatz, re-uploading) at every one of those rates, since the first stage measured the rate on one circuit only, then qubits and layers for the best circuits, and finally a confirmation of the selected cells and the reference on fresh seeds (20 to 39 per fold).

- Every cell runs 20 seeds on each of the five folds. On the reference configurations, the spread of the paired seed differences gives a smallest detectable gap of about 0.017 in validation AUC-ROC at 20 seeds (80% power) and about 0.024 at 10, so the count stays at 20 in every stage.
- Cells are ranked on validation AUC-ROC, each seed averaged over its folds first (`results_table.py`). A gap below 0.02 counts as a tie, stated before the runs, and every tied cell goes on to the next stage. Recall, F1, and accuracy are reported but not ranked on, since they depend on the 0.5 threshold.
- The search stages are exploratory: they rank, and their comparisons against the reference (`compare_configurations.py --reference`) are read as screening. The confirmatory comparisons, and the only use of the test cohort, are in the confirmation stage, where the final configurations are reported on test next to validation.

---

## 5. Telemetry, Metric Aggregation & Evaluation Flow

Training and evaluation lifecycles are decoupled from serialization and plotting:

```mermaid
flowchart LR
    subgraph Execution ["Model Execution"]
        TRAINER["BaselineTrainer<br/>(Loss, Optimization, StepLR, Validation)"]
        EVAL["ModelEvaluator<br/>(Batch Inference, Raw Probs, Labels)"]
    end

    subgraph MetricsDTO ["Stateless Metrics Engine"]
        ANALYZER["MetricsAnalyzer<br/>- Accuracy, Precision, Recall, F1, AUC, Log Loss<br/>- Confusion Matrix"]
        DTO_INDIV["EvaluationResult (DTO)"]
        DTO_AGGR["AggregateMetrics (DTO)<br/>(mean, std, min, max)"]
        DTO_HIST["TrainingHistory (DTO)<br/>(one EpochRecord per epoch)"]
    end

    subgraph Storage ["Telemetry Storage"]
        JSON_STORE["Test results JSON<br/>(metrics/{paradigm}/{config_id}/test_results.json: cohort, configuration, subjects per fold, individual_runs of every fold + aggregated_statistics)"]
        JSON_VAL["Validation results JSON<br/>(same schema, cohort = val)"]
        JSON_HIST["History JSON<br/>(histories/{paradigm}/{config_id}/fold_{i}/seed_{n}.json: spec, extras, epochs)"]
        LOGS["Timestamped Logs<br/>(logs/YYYYMMDD_HHMMSS_*.log)"]
    end

    subgraph Selection ["Selection & Report"]
        SELECT["select_backbone / select_best_validation_run / select_best_seed<br/>(reads validation JSON only)"]
        CATALOG["catalog<br/>(--study, --where, compact labels)"]
        REPORT["build_comparative_report<br/>(mean / std, seed and fold spread on test and validation, seed selected on validation as its fold ensemble on test)"]
        TABLE["results_rows / compare_with_reference<br/>(many configurations ranked on validation; paired tests against a reference, one Holm family)"]
    end

    subgraph Visualization ["Visualization (dementia_boost.viz)"]
        METRIC_PLOTS["Metric plots<br/>(distributions, ROC curves, confusion matrix, comparison across configurations)"]
        LOSS_PLOTS["Loss plots<br/>(per run, per configuration, comparison across configurations)"]
        STUDY_PLOTS["Study plots<br/>(fold by seed grids, heatmaps, trends, Ansatz dot plot, paired and bootstrap differences)"]
    end

    TRAINER --> EVAL
    EVAL --> ANALYZER
    ANALYZER --> DTO_INDIV --> JSON_STORE
    ANALYZER --> DTO_AGGR --> JSON_STORE
    ANALYZER --> JSON_VAL
    JSON_VAL --> SELECT
    JSON_VAL --> REPORT
    JSON_STORE --> REPORT
    CATALOG --> REPORT
    CATALOG --> TABLE
    JSON_VAL --> TABLE
    JSON_STORE --> TABLE
    TABLE --> STUDY_PLOTS
    TRAINER --> LOGS
    JSON_STORE --> METRIC_PLOTS
    JSON_VAL --> METRIC_PLOTS
    TRAINER --> DTO_HIST --> JSON_HIST
    JSON_HIST --> LOSS_PLOTS
```

Evaluation, selection, and reporting follow one protocol: choices are made on validation, and results are reported on test first.

- **Evaluation.** `evaluate_paradigm` (`checkpoint_evaluation`) finds the finished runs of a paradigm through their histories, builds each configuration's model from its own spec, evaluates every checkpoint once on its fold's `val` cohort and once on `test` (each fold's loaders built once), and writes `metrics/<paradigm>/<config_id>/{val,test}_results.json` with the runs of every fold, ordered by fold. Each file carries a `cohort` marker, the `configuration` (ID, label, spec without seed, fold, and backbone), every run's `seed` and `fold`, `fold_subject_ids` (per fold, the subject of each slice in the order of that fold's runs' labels and probabilities, from the sorted file list the unshuffled loaders read), and `subject_ids`, the same list once when every fold shares it (the test cohort; null for validation), so metrics can also be computed per patient. Its `aggregated_statistics` are over every fold and seed.
- **Selection.** `select_best_validation_run` and `select_backbone(layout, fold)` (which resolves the best baseline run of a fold to its spec) accept only a file marked `val`, keep the runs of the fold when one is given, and rank by validation AUC-ROC, then F1, then lowest log loss, then run ID; anything else raises, so test metrics never decide a choice. `select_best_seed` chooses the seed a configuration reports: each seed that ran every fold is averaged over its folds and the seeds are ranked by the same keys, then the smallest seed. A seed is one training recipe over every fold, so averaging first prefers a seed that is good on every fold over one that was lucky on one. The isolated ROC curve and confusion matrix show that seed's fold ensemble on test (`seed_ensemble`).
- **Report.** `build_comparative_report` (`scripts/metrics/generate_improvement_report.py`) takes one configuration per paradigm (the only one with results, the one named with `--config`, or the one a `--study` or `--where` leaves) and refuses paradigms trained on different splits. It leads with the mean and standard deviation over every fold and seed on test, next to them the spread across seeds (`seed_std`, the standard deviation of each seed's mean over its folds) and across folds (`fold_std`, the standard deviation of each fold's mean over its seeds), and the test metrics of the seed selected on validation, scored as the ensemble of its fold models (`selected_seed_ensemble`; the seed is in `metadata.selected_seeds`); then the same statistics on validation, and the percentage changes between the means of each cohort (`comparisons.test`, `comparisons.validation`). `ensemble` gives, per paradigm, the test metrics of each seed's fold ensemble (`fold_ensemble`: every fold model of a seed scores the same test slices, their probabilities are averaged, and the metric is computed per seed and summarised over the seeds; a seed missing a fold is refused). `chance_reference` gives, per cohort and fold, the accuracy of always answering the majority class (each fold's validation cohort holds other patients; on test every fold gives the same value) and, per paradigm, in total and per fold, the runs that predict a single class (only negative, only positive), have recall 0, or score at or below their own fold's majority-class accuracy, read from each run's confusion matrix (`telemetry/statistics.py`). It also counts the runs whose output is the same for every slice (`constant_output`, probabilities spread by at most 1e-6), which tells a head that stopped responding to its input apart from one whose outputs vary but all fall on one side of the threshold. The measured results are in the README.
- **Paired comparison.** `compare_paired` (`scripts/metrics/compare_configurations.py`) compares two configurations of one split seed by seed. Each seed's metric is first averaged over its folds, and only then are the seeds paired: the runs of one seed on different folds share the seed but not the patients, so pairing every (fold, seed) would count one seed several times. Only seeds that ran every fold are used, and configurations on different folds are refused. Each run's seed is read from the results file. Per metric it gives wins, losses, and ties of `first - second`, the median difference, the Hodges-Lehmann estimate (the median of the Walsh averages) with a 95% interval, and the Wilcoxon signed-rank p-value, raw and Holm-adjusted over the metrics. It also says whether one seed gave both configurations the same initial weights, which holds for heads of the same shape (same paradigm, qubits, layers, and Ansatz, or same classical head and width; the embedding has no weights). The test measures seed noise only: both configurations are scored on the same patients.
- **Patient-level comparison.** `bootstrap_patients` (the same script with `--patients`) turns each seed's slice probabilities into one probability per patient (`patient_probabilities`: within a run the mean over the patient's slices, then the mean over the seed's runs that saw the patient, so on test the seed's fold models are averaged and on validation every dev patient comes from the one fold that validated it), computes the seed-mean metric over the patients, and resamples the patients with replacement within each class (2,000 resamples, seeded), giving a 95% percentile interval for each configuration and, on the same resamples, for their difference. This adds the noise of which patients were drawn, which the seed spread cannot see. Results files without subject IDs are refused; re-running the evaluation records them. With `keep_resamples`, each difference also lists its value on every resample, for the bootstrap figure.
- **Choosing configurations.** `telemetry/catalog.py` is shared by every analysis tool. `--study <name>` keeps the configurations of a study manifest; `--where field=value[,value...]` (repeatable; values within one condition are alternatives, conditions are combined) keeps configurations by spec field, with values parsed by the field's type and normalised like the spec; `--exclude` leaves IDs out; `--paradigm` restricts paradigms where a tool reads several. A condition on a field a paradigm cannot set (`uses_field`, for example `ansatz` for the baseline) leaves that paradigm unfiltered, so `--where ansatz=paper` still reports the baseline and CTL next to the matching quantum heads; `seed` and `fold` are refused, since every configuration holds all of them. `ConfigurationFilter.accepts` applies the selection to a configuration and its spec.
- **Results table.** `results_rows` (`telemetry/results_table.py`, `scripts/metrics/results_table.py`) gives one row per configuration: its compact label, run, seed, and fold counts, and per metric the mean over seeds with its seed interval (`seed_interval`: each seed averaged over its folds, then the 95% Student t interval of the mean of the seed values, clipped to [0, 1]; the folds are not replicates, because they share their training patients and every configuration sees the same folds), `seed_std`, `fold_std`, the collapsed-run counts against each fold's own majority class, and the circuit and total trainable weight counts (`models/weight_counts.py`, counted on the built modules). Rows are ranked on validation (`rank_rows`); `--test` adds the test columns and the fold ensemble, which are shown but never sorted on. It writes CSV and Markdown.
- **Comparison with a reference.** `compare_with_reference` (`compare_configurations.py --reference <config_id>` with candidates by ID, `--study`, or `--where`) runs `compare_paired` of every candidate against the reference and adjusts all the p-values of one cohort with Holm as one family, over every (candidate, metric) pair, so screening many cells does not inflate the false positives. Validation is compared by default and `--test` adds test. Each comparison also keeps the paired seeds and each seed's difference. The result is written to `metrics/comparisons/<reference>_reference.json` with the candidates' labels, and printed as one Markdown row per candidate, ordered by the validation Hodges-Lehmann estimate.
- **Study figures.** `viz/study_plots.py` decides which figures a selection gets and prepares their data from the telemetry functions above; `viz/study_visualizer.py` (`StudyVisualizer`) only draws. For every configuration of a selection, of any paradigm, a grid of the metric with one row per seed and one column per fold (`fold_seed_matrix`, `telemetry/statistics.py`), a column of seed means (the values the seed interval is computed from, blank for a seed missing a fold) and a row of fold means, on one colour scale for the whole selection; for a baseline, each fold's selected backbone is outlined, read from validation also on the test grid. It shows whether a mean rests on one fold or a few seeds, and how far the selected backbone stands from the other seeds. For the quantum configurations of a selection: a heatmap of the metric over qubits (rows) and layers (columns), one panel per combination of the other varying fields; the metric against the circuit learning rate (`quantum_lr`, or `lr` when shared, on a log axis) and against the circuit weight count, one line per combination of the other fields; and each Ansatz with and without re-uploading, one panel per embedding, with every seed's fold-averaged value next to the mean, the seed interval, and the fold spread. Validation is drawn by default and `--test` adds the test figures (`*_test.png`). From a comparison file, `--comparison` draws every candidate's seed differences with the Hodges-Lehmann estimate and interval, and, when the comparison kept its resamples, the bootstrap distribution of each patient-level difference. The figures go to `plots/studies/<study>/` and `plots/comparisons/<file>/`.
- **Histories.** `BaselineTrainer` only sees the train and validation loaders, so the per-epoch `val_loss` and `val_acc` are validation values; `lr` is the rate of the first optimizer group, and `groups` holds the per-group rate, displacement, and gradient norm (section 4.1). It records a `TrainingHistory` and writes it to JSON (every `history_save_every` epochs, default 10, and on exit, atomically), and never plots. The plotting steps live in `dementia_boost.viz` (`run_plots`, `MetricsVisualizer`); the scripts under `scripts/viz` are thin callers. The per-configuration figures name the configuration by its presentation name (`viz/display_names.py`) and, for the evaluation figures, the cohort drawn.

---

## 6. Directory and Module Structure

```
dementia-boost/
├── configs/
│   └── studies/                           # Parameter study files (TOML), one per search stage (4.2)
├── docs/                                  # Research documentation and specifications
│   ├── architecture.md                    # System architecture and technical overview
│   ├── qtl_research_goals_activities.md   # 12-month research schedule and activities
│   └── qtl_to_boost_dementia_detection.md # Foundational paper (Bhowmik et al. 2025)
├── src/dementia_boost/
│   ├── core/                              # Seeds, run identity (RunSpec, hash IDs), results layout (section 2.1)
│   ├── data/                              # ETL, test cohort and folds, manifest, guards, loaders, feature cache (2.2)
│   ├── models/                            # Backbone, classical and quantum heads, builder, weight counts (3)
│   │   ├── classical_cnn/                 # LeNet backbone, classical head registry, DementiaClassifier
│   │   └── quantum_cnn/                   # Qiskit embeddings, blocks, circuit, layer, head, runner (3.2, 3.3)
│   ├── training/                          # Trainer, optimizer and instrumentation, Qiskit run, fold features, studies and shards, evaluator, evaluation (4, 5)
│   ├── telemetry/                         # Metrics, histories, run listing, catalog, selection, report, results table, statistics, logger (5)
│   ├── viz/                               # All plotting code, study figures included; the viz scripts only call it (5)
│   └── analysis/                          # Diagnostics that train nothing: circuit trainability (3.4)
├── scripts/                               # Entry points, all run with uv run
│   ├── etl_pipeline.py, audit_cohorts.py  # Build the split; check that no subject is in two cohorts
│   ├── list_runs.py                       # Look up configurations and runs by hash ID
│   ├── training/                          # One multi-seed training script per paradigm; the study runner
│   ├── metrics/                           # One evaluation script per paradigm, comparative report, results table, paired comparisons
│   ├── viz/                               # One plotting script per paradigm, loss, comparison, and study figures
│   └── analysis/                          # Circuit trainability diagnostic
└── tests/                                 # Unit and integration tests
```
