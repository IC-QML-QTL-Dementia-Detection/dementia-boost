# Quantum Transfer Learning to Boost Dementia Detection

## Overview

This project reproduces and extends the foundational research on applying **Quantum Transfer Learning (QTL)** to the classification of Dementia from structural brain MRI scans (OASIS-II dataset), based on Bhowmik et al. (2025).

The core hypothesis is that a **Dressed Quantum Neural Network (DQNN)**, composed of a classical pre-net for dimensionality reduction, a Parameterized Quantum Circuit (PQC / Ansatz) for feature processing in Hilbert space, and a classical post-net for logit output, improves performance and reduces the variance across seeds when transferring features from a "weak" or suboptimal classical Convolutional Neural Network (CNN) backbone.

---

## Project Goals and Status

The 12-month plan (`docs/qtl_research_goals_activities.md`) has six activities: reproduce the paper's model (A1), implement alternative feature maps such as the $ZZ$-Feature Map (A2), optimise how the features are delivered to the circuit (A3), run on IBM quantum hardware (A4), measure noise resilience (A5), and write up the results (A6).

- **A1, done.** OASIS-II ETL with a fixed patient-level test cohort and five patient-grouped cross-validation folds, the LeNet baseline, classical transfer learning (CTL), and the Dressed Quantum Network on Qiskit. A Hadamard layer precedes the RZ embedding, because the circuit as drawn in the paper is a constant function (`docs/architecture.md`, section 3.1). The reference results with cross-validation are below; the earlier single-split results are kept after them.
- **A2, in progress.** The RX embedding and the ZZ feature map (full and nearest-neighbour) run on the Qiskit head (results on the earlier split below). The parameter study over the circuit learning rate, embeddings, Ansätze, re-uploading, qubits, and layers runs in stages under the cross-validation protocol; the results below are updated as each stage lands.

---

## Code Structure

The code under `src/dementia_boost` is split into layers with one responsibility each: `core` (seeds, run identity, file layout), `data` (ETL, split, loaders, feature cache), `models` (backbone and heads), `training`, `telemetry` (metrics, selection, report), `viz` (all plotting), and `analysis` (diagnostics that train nothing). The scripts under `scripts/` are entry points. [docs/architecture.md](docs/architecture.md) describes each layer, the circuits and their mathematics, and the evaluation protocol.

---

## Results with Cross-Validation (preliminary)

> [!NOTE]
> **Preliminary results.** These are the reference configurations of the three paradigms under the cross-validation protocol, run on the full dataset, followed by the first stage of the parameter study (the circuit learning rate). The reference configurations are the reference the study is compared with, and this section is updated as each stage of the study lands. They still do not reproduce the base paper (73.1%, 86.4%, and 91.3% accuracy for the baseline, CTL, and QTL).

**Setup.** A fixed test cohort of 41 subjects (365 slices; the same subjects as the earlier split below) and 95 development subjects in five patient-grouped folds of 19, 19, 19, 18, and 18 validated subjects, each fold with both classes (8 to 10 subjects per class); `OAS2_0001` and `OAS2_0002` are pinned to training, so 93 subjects are ever validated. Each fold has its own backbone, the best of 100 baseline seeds on that fold's validation cohort. Each head runs 20 seeds on every fold (100 runs per configuration); the baseline row covers all 500 baseline runs. Every configuration is the paper's reference: learning rate 1e-4 for every weight, `StepLR` 0.75 every 10 epochs, 100 epochs, batch 64; the quantum head uses the angle embedding and the `paper` Ansatz at 6 qubits and 4 layers. Cells are the mean $\pm$ standard deviation over every fold and seed, and the last two columns are the change of each paradigm's mean against the baseline's mean, in percent. The values come from the comparative report (`data/results/metrics/comparative_report.json`), the results table, and the paired comparisons (Quickstart, section 5).

#### Test cohort (reference result)

| Metric           | Baseline      | CTL           | Qiskit QTL    | CTL $\Delta$ vs Baseline (%) | Qiskit QTL $\Delta$ vs Baseline (%) |
| :--------------- | :-----------: | :-----------: | :-----------: | :--------------------------: | :---------------------------------: |
| **Accuracy**     | 0.600 $\pm$ 0.075 | 0.632 $\pm$ 0.038 | 0.636 $\pm$ 0.034 |             +5.3             |                +6.0                 |
| **Precision**    | 0.494 $\pm$ 0.229 | 0.561 $\pm$ 0.192 | 0.618 $\pm$ 0.086 |            +13.7             |                +25.2                |
| **Recall**       | 0.479 $\pm$ 0.288 | 0.426 $\pm$ 0.189 | 0.427 $\pm$ 0.130 |            -11.1             |                -10.7                |
| **F1-Score**     | 0.461 $\pm$ 0.216 | 0.474 $\pm$ 0.180 | 0.496 $\pm$ 0.111 |             +2.8             |                +7.7                 |
| **AUC-ROC**      | 0.648 $\pm$ 0.082 | 0.676 $\pm$ 0.048 | 0.692 $\pm$ 0.032 |             +4.3             |                +6.9                 |

#### Validation cohort (development result)

Each run is scored on its own fold's validation cohort, which also selected that fold's backbone.

| Metric           | Baseline      | CTL           | Qiskit QTL    | CTL $\Delta$ vs Baseline (%) | Qiskit QTL $\Delta$ vs Baseline (%) |
| :--------------- | :-----------: | :-----------: | :-----------: | :--------------------------: | :---------------------------------: |
| **Accuracy**     | 0.580 $\pm$ 0.088 | 0.663 $\pm$ 0.069 | 0.682 $\pm$ 0.048 |            +14.1             |                +17.5                |
| **Precision**    | 0.464 $\pm$ 0.240 | 0.633 $\pm$ 0.247 | 0.730 $\pm$ 0.136 |            +36.4             |                +57.2                |
| **Recall**       | 0.442 $\pm$ 0.294 | 0.439 $\pm$ 0.221 | 0.453 $\pm$ 0.153 |             -0.6             |                +2.5                 |
| **F1-Score**     | 0.424 $\pm$ 0.216 | 0.493 $\pm$ 0.206 | 0.538 $\pm$ 0.125 |            +16.4             |                +27.0                |
| **AUC-ROC**      | 0.587 $\pm$ 0.095 | 0.686 $\pm$ 0.087 | 0.707 $\pm$ 0.062 |            +16.9             |                +20.6                |

#### AUC-ROC in detail

The 95% interval is over the seeds, each seed averaged over its five folds first (folds share training patients, so they are not independent replicates). The seed spread is the standard deviation of those seed means, the fold spread that of the fold means. The fold ensemble averages each seed's five fold models on the test slices. Single-class runs predict one class for every test slice. With these spreads, 20 seeds per fold detect a validation AUC-ROC gap of about 0.017 between two configurations, so the parameter study counts a gap below 0.02 as a tie.

| | Validation (95% interval) | Test (95% interval) | Seed spread (val) | Fold spread (val) | Test, fold ensemble | Single-class runs (test) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Baseline** | 0.587 [0.574, 0.599] | 0.648 [0.635, 0.661] | 0.062 | 0.047 | 0.684 | 148 of 500 |
| **CTL** | 0.686 [0.675, 0.696] | 0.676 [0.666, 0.686] | 0.022 | 0.073 | 0.701 | 10 of 100 |
| **Qiskit QTL** | 0.707 [0.701, 0.714] | 0.692 [0.688, 0.697] | 0.014 | 0.056 | 0.716 | 1 of 100 |

![Test metric distributions over every fold and seed, baseline, CTL, and Qiskit QTL](docs/figures/cv_metric_comparison_test.png)

![Validation AUC-ROC of the Qiskit QTL head by seed and fold, with seed and fold means](docs/figures/cv_fold_seed_auc_qiskit_qtl.png)

![Paired validation AUC-ROC differences against CTL, one point per seed, with the Hodges-Lehmann estimate and 95% interval](docs/figures/cv_paired_auc_against_ctl.png)

![Validation loss across paradigms, median and interquartile range over every fold and seed](docs/figures/cv_loss_comparison.png)

### Observations (preliminary)

- **Both heads beat the baseline; the quantum head and CTL are close.** Paired seed by seed (each seed averaged over its folds), the quantum head's validation AUC-ROC is above CTL's by 0.022 (Hodges-Lehmann estimate, 95% interval 0.009 to 0.034; 17 of 20 seeds; Holm-adjusted p = 0.005). On test the gap is 0.012 (interval 0.004 to 0.028; p = 0.004 after adjustment), but per patient it is 0.008 with a bootstrap interval of -0.020 to 0.040: the gap holds across seeds on these 41 test patients and is not established for other patients. These comparisons use the same seeds the search would use; a confirmation on fresh seeds comes at the end of the parameter study.
- **The folds vary more than the seeds.** The quantum head's validation AUC-ROC ranges from 0.63 to 0.80 between fold means, against a seed spread of 0.014. Fold 0 is the hardest for every paradigm, and most of the quantum head's lead over CTL comes from it. On test the fold spread is small (0.015 to 0.023), since every fold model is scored on the same cohort.
- **The quantum head collapses least.** 1 of 100 quantum runs predicts a single class on test and none gives a constant output, against 10 and 3 for CTL and 148 and 90 of 500 for the baseline. Every quantum run reaches a validation AUC-ROC of at least 0.56.
- **Its probabilities sit close to 0.5.** The quantum head has a higher validation loss than CTL (median 0.653 against 0.637) and a higher AUC-ROC, so it ranks the slices well with weakly separated probabilities. Averaged per patient on test, its recall is 0.076 below CTL's (interval -0.137 to -0.024), while slice-level recall ties. Threshold metrics are therefore reported, but configurations are ranked on AUC-ROC.
- **At the paper's learning rate the circuit weights barely move.** Over 100 epochs the largest change of any circuit weight in any run is 0.028 rad (median root mean square 0.005 rad), against initial weights spread over $[-\pi, \pi]$ and the bound of about 0.044 rad that Adam and the scheduler allow (`docs/architecture.md`, section 4.1). The validation loss has flattened by epoch 100 (median change 0.0006 over the last 10 epochs) because the scheduler has shrunk the rate, not because training stopped early. The first stage of the parameter study, below, trains the circuit weights at their own, larger rates.
- **Most of the lead over CTL comes from the classical layers around the circuit,** not from the circuit: the same head without the circuit (`tanh_bottleneck`) reaches the same validation AUC-ROC (Classical Control, below).

### Parameter Study: Circuit Learning Rate (validation only)

The first stage of the study (`configs/studies/lr_search.toml`) trains the reference circuit with the circuit weights at seven learning rates and the classical layers at 1e-4, 100 runs per rate on the same folds and backbones. Configurations are ranked on validation, and test results are reported only for the final configurations, so none are given here. AUC-ROC has the 95% interval over the seeds; the circuit movement is the median root mean square change of the circuit weights over 100 epochs.

| Circuit learning rate | AUC-ROC (95% interval) | Seed spread | Recall | F1-Score | Single-class runs | Circuit movement (rad) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1e-4 | 0.707 [0.701, 0.714] | 0.014 | 0.453 | 0.538 | 1 of 100 | 0.005 |
| 3e-4 | 0.707 [0.701, 0.713] | 0.013 | 0.464 | 0.550 | 1 of 100 | 0.016 |
| 1e-3 | 0.710 [0.704, 0.716] | 0.013 | 0.482 | 0.566 | 1 of 100 | 0.051 |
| 3e-3 | 0.712 [0.706, 0.717] | 0.012 | 0.520 | 0.591 | 1 of 100 | 0.127 |
| 1e-2 | 0.713 [0.709, 0.717] | 0.009 | 0.562 | 0.613 | 0 of 100 | 0.281 |
| 3e-2 | 0.714 [0.709, 0.718] | 0.010 | 0.574 | 0.617 | 0 of 100 | 0.553 |
| 1e-1 | 0.710 [0.705, 0.714] | 0.009 | 0.575 | 0.616 | 0 of 100 | 1.510 |

![Validation AUC-ROC of the Qiskit QTL head against the circuit learning rate, mean and 95% interval over the seeds](docs/figures/cv_auc_against_circuit_lr.png)

- **The rate hardly changes the AUC-ROC.** The seven rates lie within 0.006, below the 0.02 that counts as a tie. Against the reference configuration, the best rates gain about 0.006 seed by seed, which is not significant even before the Holm adjustment (p = 0.076 at 1e-2).
- **Larger rates raise the recall and make the head steadier.** From 3e-3 up, recall (+0.06 to +0.12) and F1-score (+0.05 to +0.08) are above the reference (Holm-adjusted p < 0.001). The predicted probabilities spread away from 0.5, so more slices cross the threshold, while their ranking barely changes; precision falls (0.730 to 0.671). From 1e-2 up, no run predicts a single class and the seed spread is about a third lower.
- **Training the circuit weights adds little to the ranking.** At 1e-2 they move about 50 times further than at 1e-4 for a gain of less than 0.01 in AUC-ROC.
- **The highest rates overfit more.** At 1e-1 the median training loss ends at 0.471 against 0.601 on validation (0.621 against 0.653 at 1e-4).
- **The 1e-4 row repeats the reference configuration** with the rate set explicitly, and its 100 runs are identical to the reference's. Training is reproducible: a run depends on its seed and fold, not on the process that trained it.

### Classical Control: the Quantum Head without the Circuit (validation only)

The `tanh_bottleneck` head keeps the quantum head's classical layers (`Linear(2304 -> 6)`, $\tanh \cdot \pi/2$, `Linear(6 -> 1)`) and removes the circuit, so the two differ only in the circuit. It ran on the same folds, backbones, and seeds, 100 runs at the paper's learning rate. The losses are medians over the runs at epoch 100.

| Head | AUC-ROC (95% interval) | Seed spread | Recall | F1-Score | Single-class runs | Training loss | Validation loss |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| CTL (the paper's head) | 0.686 [0.675, 0.696] | 0.022 | 0.439 | 0.493 | 10 of 100 | 0.581 | 0.637 |
| **Control, no circuit** | 0.705 [0.702, 0.708] | 0.006 | 0.607 | 0.624 | 0 of 100 | 0.393 | 0.643 |
| Qiskit QTL, reference | 0.707 [0.701, 0.714] | 0.014 | 0.453 | 0.538 | 1 of 100 | 0.621 | 0.653 |
| Qiskit QTL, circuit rate 1e-2 | 0.713 [0.709, 0.717] | 0.009 | 0.562 | 0.613 | 0 of 100 | 0.507 | 0.606 |

- **The circuit adds no measurable AUC-ROC here.** The reference quantum head is 0.002 above the control (Hodges-Lehmann estimate, 95% interval -0.005 to 0.009). At a circuit rate of 1e-2 the gap is 0.008 (interval 0.004 to 0.014; Holm-adjusted p = 0.066), still below the 0.02 that counts as a tie, and per patient it is -0.003 (-0.027 to 0.021).
- **The stability is not specific to the circuit either.** The control has the smallest seed spread of all heads and no single-class run. It beats the paper's CTL head by 0.019 (17 of 20 seeds; Holm-adjusted p = 0.008), so the width, the activation, and the missing dropout of the head explain most of what the quantum head gains over CTL.
- **The circuit does overfit less.** The control ends with a training loss of 0.393 against 0.643 on validation, and 21 of its 100 runs end above chance level (ln 2) on validation, against 1 at a circuit rate of 1e-2.
- **Scope.** One circuit at 6 qubits and 4 layers. The next stage of the study tests the other circuits, and the control is a reference they have to beat.

---

## Activity 1 Results (earlier single split)

The numbers below come from 100 seeds per paradigm on one patient-level split of the OASIS-II subset (76 training, 19 validation, and 41 test subjects; 698, 171, and 365 slices). They were produced with that single split, before the code moved to cross-validation (Quickstart, section 2), and are kept for comparison; the results above replace them. The test cohort of the cross-validation scheme is the same 41 subjects, so the test numbers stay comparable. Each paradigm has one configuration: learning rate 1e-4, 100 epochs, and for the quantum head 6 qubits and 4 layers. The transfer-learning heads use the baseline backbone selected on validation. Every cell is the mean $\pm$ standard deviation across seeds, and the last two columns are the change of each paradigm's mean against the baseline's mean, in percent. The values come from the comparative report of that run.

> [!IMPORTANT]
> **These results do not reproduce the base paper.** The paper reports 73.1% accuracy for the baseline, 86.4% for CTL, and 91.3% for QTL. Under the protocol used here, all three paradigms stay between 59% and 63% accuracy on test, and predicting the majority class (Nondemented) for every slice already gives 55.9%. We report the numbers as measured, and the next section lists the points where we deviate from the paper and why.

### Quantitative Comparison Across Paradigms

#### Test cohort (reference result)

The test cohort is never used for training, monitoring, or selection.

| Metric           | Baseline      | CTL           | Qiskit QTL    | CTL $\Delta$ vs Baseline (%) | Qiskit QTL $\Delta$ vs Baseline (%) |
| :--------------- | :-----------: | :-----------: | :-----------: | :--------------------------: | :---------------------------------: |
| **Accuracy**     | 0.595 $\pm$ 0.073 | 0.608 $\pm$ 0.031 | 0.625 $\pm$ 0.032 |             +2.3             |                +5.2                 |
| **Precision**    | 0.494 $\pm$ 0.219 | 0.494 $\pm$ 0.232 | 0.607 $\pm$ 0.072 |             -0.1             |                +22.8                |
| **Recall**       | 0.478 $\pm$ 0.284 | 0.356 $\pm$ 0.217 | 0.416 $\pm$ 0.124 |             -25.6            |                -13.0                |
| **F1-Score**     | 0.459 $\pm$ 0.209 | 0.398 $\pm$ 0.209 | 0.485 $\pm$ 0.095 |             -13.4            |                +5.6                 |
| **AUC-ROC**      | 0.639 $\pm$ 0.076 | 0.653 $\pm$ 0.045 | 0.663 $\pm$ 0.020 |             +2.2             |                +3.7                 |

#### Validation cohort (development result)

The validation cohort selects the backbone and monitors training, so these values are higher than a fresh cohort would give. They are shown to make that gap visible.

| Metric           | Baseline      | CTL           | Qiskit QTL    | CTL $\Delta$ vs Baseline (%) | Qiskit QTL $\Delta$ vs Baseline (%) |
| :--------------- | :-----------: | :-----------: | :-----------: | :--------------------------: | :---------------------------------: |
| **Accuracy**     | 0.628 $\pm$ 0.090 | 0.685 $\pm$ 0.077 | 0.720 $\pm$ 0.048 |             +8.9             |                +14.5                |
| **Precision**    | 0.575 $\pm$ 0.263 | 0.689 $\pm$ 0.342 | 0.851 $\pm$ 0.129 |             +19.8            |                +48.0                |
| **Recall**       | 0.511 $\pm$ 0.284 | 0.437 $\pm$ 0.243 | 0.496 $\pm$ 0.129 |             -14.5            |                 -2.9                |
| **F1-Score**     | 0.510 $\pm$ 0.229 | 0.511 $\pm$ 0.253 | 0.610 $\pm$ 0.105 |             +0.2             |                +19.6                |
| **AUC-ROC**      | 0.649 $\pm$ 0.088 | 0.739 $\pm$ 0.067 | 0.767 $\pm$ 0.029 |             +13.8            |                +18.1                |

The report also gives the percentage changes against CTL. Relative changes of small, noisy means can look large (the recall of CTL is 0.356 $\pm$ 0.217), so read them next to the raw values and the spread.

![Validation loss across paradigms, median and interquartile range over seeds](docs/figures/loss_comparison.png)

![Test metrics of the baseline across seeds](docs/figures/baseline_metric_distribution.png)

### Key Observations & Findings

- **The paper's accuracies are not reproduced.** Test accuracy is 59.5% to 62.5% for all three paradigms, against 55.9% for always predicting the majority class, and AUC-ROC is 0.64 to 0.66. The gaps between paradigms are smaller than the baseline's spread across seeds (0.076), so with one split, one backbone, and 41 test subjects they are within the noise. Validation values are higher, as expected for the cohort that selects the backbone.
- **The baseline is unstable**: test accuracy ranges from 44% to 72% across seeds, and 29 of 100 runs predict a single class on test (15 only Nondemented, 14 only Demented).
- **CTL is steadier, not better**: accuracy standard deviation falls to 0.031, the mean barely moves (+2.3%), recall falls (0.356), and 17 of 101 runs predict only Nondemented on test.
- **QTL is more stable; the large gain does not reproduce**: against CTL, the quantum head has the same accuracy spread (0.032 against 0.031) but half the AUC-ROC spread (0.020 against 0.045), a smaller recall spread (0.124 against 0.217), and 2 of 101 runs predicting a single class against 17. Precision rises (+22.8% over the baseline) and accuracy slightly (+5.2%), but recall stays below the baseline and AUC-ROC barely above CTL's. Part of the effect may come from the 6-dimensional bottleneck rather than the circuit; a classical head with the same bottleneck has not been run.
- **Gradients**: the quantum head trains with loss-level SPSA gradient estimates, because exact parameter-shift needs about 204 circuits per sample at 6 qubits and 4 layers. An earlier version of the head ran on PennyLane with exact gradients; its means matched the Qiskit head's, so PennyLane was dropped and Qiskit, which the hardware and noise studies need anyway, is the only framework.
- **The validation loss was still falling slowly at epoch 100.** The cross-validation runs above measured why: the learning rate (1e-4, decayed every 10 epochs) leaves the circuit weights almost where they started, and the late fall is a plateau under the decayed rate.

### Deviations from the Base Paper

We could not reproduce the paper's numbers with its description, and we changed two things that we found to be incorrect:

- **The circuit as drawn is a constant function.** Starting from the all-zero state, the paper's gate sequence (RZ, CNOT, CRY) never leaves that state up to a global phase, so every expectation value is 1 for all inputs and weights and the head can only learn a bias. We added a Hadamard layer before the embedding rotation (`docs/architecture.md`, section 3.1).
- **Models were chosen on the test set.** The paper picks the 6-qubit, 4-layer configuration because it had the highest test accuracy among 24, and reports the best-performing of several classical initialisations. We train on a train cohort, monitor and select on a separate validation cohort, and use the test cohort only to report. The split is by patient, deterministic, stratified by class, recorded in `split_manifest.json`, and checked whenever the data is loaded. We also report the mean and standard deviation over 100 seeds instead of the best run. The code now selects on five validation folds instead of one (Quickstart, section 2), so a choice no longer rests on 19 subjects.

### Reading the Numbers

The numbers above came from a single split: seed 42, test ratio 0.3, validation ratio 0.2 of the non-test subjects, subjects `OAS2_0001` and `OAS2_0002` pinned to train, and the backbone with the best validation AUC-ROC (then F1, then lowest log loss). The current scripts split the non-test subjects into folds instead, so they reproduce the test cohort but not this training and validation split. The standard deviation is across seeds only; it does not include the uncertainty from the small test cohort, so it understates how much the numbers would move on a different split.

---

## Embedding Comparison (Qiskit only, earlier single split)

The embedding is the part of the circuit that loads the 6 scaled features into the qubits (`docs/architecture.md`, section 3.2, gives the mathematics). The Dressed Quantum Network above uses the paper's angle embedding. To see whether another embedding helps, the Qiskit head was also run with an RX embedding, the ZZ feature map (full entanglement, two repetitions), and a ZZ feature map with nearest-neighbour entanglement. The variational block, the backbone, the split, and every hyperparameter are the same, so the embedding is the only difference. Each configuration has 101 seeds (0 to 100) on the earlier single split; the parameter study reruns the embeddings under cross-validation.

> [!NOTE]
> **The head trains with loss-level SPSA gradient estimates.** Whether exact gradients would change the ranking, in particular for the ZZ feature maps, has not been tested. The values come from the comparative report written for each configuration.

#### Test cohort

| Metric        | Angle Embedding | RX Embedding  | ZZ-Feature Map | ZZ-Feature Map (Linear) |
| :------------ | :-------------: | :-----------: | :------------: | :---------------------: |
| **Accuracy**  | 0.625 $\pm$ 0.032   | 0.618 $\pm$ 0.035 | 0.542 $\pm$ 0.056  | 0.572 $\pm$ 0.053           |
| **Precision** | 0.607 $\pm$ 0.072   | 0.596 $\pm$ 0.075 | 0.506 $\pm$ 0.114  | 0.530 $\pm$ 0.122           |
| **Recall**    | 0.416 $\pm$ 0.124   | 0.411 $\pm$ 0.169 | 0.371 $\pm$ 0.165  | 0.324 $\pm$ 0.146           |
| **F1-Score**  | 0.485 $\pm$ 0.095   | 0.467 $\pm$ 0.128 | 0.395 $\pm$ 0.115  | 0.382 $\pm$ 0.129           |
| **AUC-ROC**   | 0.663 $\pm$ 0.020   | 0.662 $\pm$ 0.023 | 0.548 $\pm$ 0.072  | 0.581 $\pm$ 0.075           |

#### Validation cohort

| Metric        | Angle Embedding | RX Embedding  | ZZ-Feature Map | ZZ-Feature Map (Linear) |
| :------------ | :-------------: | :-----------: | :------------: | :---------------------: |
| **Accuracy**  | 0.720 $\pm$ 0.048   | 0.702 $\pm$ 0.052 | 0.556 $\pm$ 0.067  | 0.610 $\pm$ 0.070           |
| **Precision** | 0.851 $\pm$ 0.129   | 0.839 $\pm$ 0.154 | 0.567 $\pm$ 0.161  | 0.675 $\pm$ 0.170           |
| **Recall**    | 0.496 $\pm$ 0.129   | 0.485 $\pm$ 0.163 | 0.393 $\pm$ 0.191  | 0.360 $\pm$ 0.170           |
| **F1-Score**  | 0.610 $\pm$ 0.105   | 0.585 $\pm$ 0.126 | 0.425 $\pm$ 0.145  | 0.438 $\pm$ 0.157           |
| **AUC-ROC**   | 0.767 $\pm$ 0.029   | 0.770 $\pm$ 0.027 | 0.574 $\pm$ 0.090  | 0.649 $\pm$ 0.090           |

![Test metric distributions across seeds for each embedding, with the baseline, CTL, and the removed PennyLane head for reference](docs/figures/embedding_metric_comparison.png)

![Validation loss across configurations, median and interquartile range over seeds](docs/figures/embedding_loss_comparison.png)

- **RX matches the angle embedding.** Test AUC-ROC 0.662 against 0.663, with no seed-by-seed difference (RX better in 53 of 101 seeds; Wilcoxon signed-rank, p = 0.95). Accuracy is slightly lower (0.618 against 0.625), a gap detectable only on validation.
- **The ZZ feature map is worse, and more entanglement is worse.** Test AUC-ROC is 0.548 for the full map and 0.581 for the nearest-neighbour one. The full map beats the angle embedding in 8 of 101 seeds (p < 1e-15), and its validation loss stays near chance (ln 2) for all 100 epochs: the model barely trains.
- **A possible reason, not tested:** the ZZ angles $2(\pi - \tilde{z}_i)(\pi - \tilde{z}_j)$ span a wide range, so the encoded state may vary too sharply with the input for a 4-layer block trained with SPSA. The result may differ with exact gradients.
- **Scope.** One split, one backbone, 41 test subjects: in this setup a richer entangling encoding did not help, which does not show that it cannot help in general.

---

## Quickstart

### 1. Environment Setup

This project uses [`uv`](https://github.com/astral-sh/uv) to manage the dependencies, pinned in `uv.lock`:

```bash
uv sync
```

There is no need to activate the environment: run every script and tool through `uv run` (for example `uv run pytest`).

### 2. ETL, Test Cohort, and Folds

```bash
# Raw NIfTI volumes to 2D slice tensors: a fixed test cohort in test/, every
# other patient in dev/, five cross-validation folds of the dev patients, and
# data/results/split_manifest.json
uv run scripts/etl_pipeline.py
uv run scripts/etl_pipeline.py --folds 2       # fewer folds for a small sample

# Check that no patient is in both dev and test and that the folds match the
# manifest (exit status 1 otherwise)
uv run scripts/audit_cohorts.py
```

The test cohort is drawn first (30% of each class) and never changes with the folds. The other patients are dealt into `--folds` folds (default 5), stratified by class: fold i trains on every dev patient outside fold i and validates on fold i, so every dev patient validates exactly once. The patients pinned to training by `MANUAL_TRAIN_IDS` (`OAS2_0001` and `OAS2_0002`, which hold most of the images of their class) train in every fold and validate in none; `MANUAL_TEST_IDS` pins patients to test. An unknown ID, a visit ID, or an ID in both lists is rejected. Every validation cohort needs both classes, so a small sample allows only a few folds (the 8-subject local sample allows 2).

The ETL is safe to rerun: it writes into a staging directory first, the same arguments reproduce the same files, and unusable subjects are listed with a reason in the manifest. The data loader checks the files and the folds against the manifest before it returns any data.

> [!IMPORTANT]
> **Evaluation protocol.** Every run trains on one fold's training cohort and is monitored on that fold's validation cohort. Every choice (each fold's backbone, the ranking of configurations, the run highlighted in the isolated ROC curve and the confusion matrix) reads validation metrics only, and a configuration is ranked on its validation metrics averaged over every fold and seed. The `test` cohort is never used to train or to choose; it is evaluated once per checkpoint and only reported.

### 3. Training

```bash
uv run scripts/training/train_baseline.py          # 100 seeds on every fold
uv run scripts/metrics/evaluate_baseline.py        # its validation metrics select each fold's backbone
uv run scripts/training/train_ctl_multiseed.py     # 20 seeds per fold, on each fold's backbone
uv run scripts/training/train_qiskit_qtl_multiseed.py

# Any training script can be split over processes: --shard i/k trains every k-th
# run of its (fold, seed) list, restarted with the same i/k after an interruption
for i in $(seq 0 7); do uv run scripts/training/train_baseline.py --shard $i/8 & done; wait

# Qiskit head with another embedding: angle (default), rx, zz_feature_map,
# zz_feature_map_linear; --seeds N runs only the first N seeds of each fold
uv run scripts/training/train_qiskit_qtl_multiseed.py --embedding zz_feature_map

# Qiskit head with another Ansatz (variational block): paper (default),
# hardware_efficient_linear, hardware_efficient_ring, hardware_efficient_full,
# strongly_entangling, trainable_zz; --reupload repeats the embedding before
# every layer (data re-uploading)
uv run scripts/training/train_qiskit_qtl_multiseed.py --ansatz strongly_entangling --reupload

# Qiskit head with the circuit weights at their own learning rate (the pre-net
# and post-net keep 1e-4; one StepLR decays both rates by the same factor)
uv run scripts/training/train_qiskit_qtl_multiseed.py --quantum_lr 1e-2

# Classical control: the quantum head's classical layers without the circuit
# (Linear 2304 -> 6, tanh x pi/2, Linear 6 -> 1, no dropout);
# --hidden_features N sets the hidden width of either classical head
uv run scripts/training/train_ctl_multiseed.py --head tanh_bottleneck
```

The baseline runs seeds 0 to 99 on every fold, because it only serves to select each fold's backbone (the run with the best validation AUC-ROC, then F1, then lowest log loss, among that fold's runs). The transfer heads run seeds 0 to 19 on every fold, each fold on its own backbone: 100 runs per configuration at five folds, as many as the earlier 100 seeds on one split, now averaged over five validation cohorts instead of one.

Each training script writes a checkpoint and a per-epoch history (with the full run specification) per run and skips runs that already finished. Checkpoints and histories are written to a temporary file first and then moved into place, so an interrupted process never leaves a partial checkpoint that would count as finished. Besides the losses, accuracies, learning rate, and duration, every epoch of a history records under `groups`, for each optimizer parameter group (`pre_net`, `circuit`, and `post_net` for the quantum head, `model` for the others), its learning rate, how far its weights have moved from their initial values (root mean square and maximum), and the mean gradient norm over the epoch's steps (`docs/architecture.md`, section 4.1).

Leaving `--quantum_lr` out trains every weight at the classical rate, exactly as before the option existed; an explicit value, even 1e-4, is a separate configuration with its own `config_id`.

Runs are identified by hashes of their specification: `config_id` for a configuration (all its folds and seeds, each fold with its own backbone), `run_id` for one run, so changing any hyperparameter gives a new configuration that never overwrites an old one. Checkpoints and histories are written under `data/results/<kind>/<paradigm>/<config_id>/fold_<i>/` (layout in `docs/architecture.md`, section 2.1.1). To look a hash up:

```bash
uv run scripts/list_runs.py                    # one row per configuration, with its folds and seeds
uv run scripts/list_runs.py --runs             # one row per run, with its fold and seed
uv run scripts/list_runs.py --paradigm ctl     # one paradigm only
uv run scripts/list_runs.py --find dc658242    # full spec and files of an ID prefix
uv run scripts/list_runs.py --runs --csv runs.csv
uv run scripts/list_runs.py --study lr_search --where n_qubits=4,6   # filter by study and field
```

### 4. Parameter Studies

A parameter study trains many configurations of the Qiskit head, for example a range of circuit learning rates, or every Ansatz with and without re-uploading at several qubit and layer counts. It is described by a TOML file under `configs/studies/` and run by `scripts/training/run_study.py`, which trains each run exactly as `train_qiskit_qtl_multiseed.py` does. Qubit and layer counts other than 6 and 4 are set only through study files.

**How to use it:**

1. **Write the study file.** Keys of the tables are fields of the run specification (`docs/architecture.md`, section 2.1.1). `[fixed]` holds the values shared by every cell, each `[[grid]]` table is one factorial (several tables are combined as a union), and fields left out keep the values of the reference configuration (6 qubits, 4 layers, learning rate 1e-4, StepLR 0.75 every 10 epochs, 100 epochs, batch 64). `seeds = [0, 20]` runs seeds 0 to 19 in every cell, on every fold of the split, each fold on its own backbone; an optional `folds = [0, 1]` restricts the folds, for example for a pilot.

   ```toml
   name = "ansatze_6x4"
   seeds = [0, 20]

   [fixed]
   quantum_lr = 1e-2

   [[grid]]
   ansatz = ["paper", "hardware_efficient_linear", "strongly_entangling"]
   reupload = [false, true]
   ```

   `configs/studies/lr_search.toml` is a complete example (seven circuit learning rates, 700 runs at five folds). `configs/studies/reference.toml` is the reference configuration as a one-cell study: the same runs, with the same IDs, as `train_qiskit_qtl_multiseed.py` without options, but trained one thread per process and selectable with `--study reference`. `configs/studies/circuits_6x4.toml` is the second stage of the parameter study: every Ansatz, with and without re-uploading, on the angle and RX embeddings, at the seven circuit learning rates (168 cells, 16,800 runs at five folds, 700 of them shared with `lr_search`).

2. **Check it with a dry run.** Nothing is trained or written; the file is validated (unknown fields, folds the split does not have, values a quantum head does not accept, unregistered embeddings or Ansätze, two cells with the same configuration), and the cells, the runs already done, the runs each shard still has to train with a time estimate from finished runs, and the configurations shared with other studies are printed:

   ```bash
   uv run scripts/training/run_study.py configs/studies/lr_search.toml --dry-run --shard 0/8
   ```

3. **Run it, one process per core.** `--shard i/k` trains every k-th run starting at run i, so `0/k` to `k-1/k` split the study without overlap and each shard gets a share of every cell. Each process uses one thread (`--threads N` to change it):

   ```bash
   for i in $(seq 0 7); do
       uv run scripts/training/run_study.py configs/studies/lr_search.toml --shard $i/8 &
   done
   wait
   ```

   Without `--shard` one process trains the whole study. On a remote machine, start the shards inside `tmux` (or under `nohup`, with each shard's standard error sent to a file), so that a closed or dropped session does not stop them.

4. **Restart after an interruption** with the same command and the same `i/k`: finished runs are skipped, and a run that was interrupted is trained again from the start. Shards running at the same time must all use the same k, and two studies that share configurations should not run at the same time (the dry run lists them).

5. **Evaluate and compare.** Run the dry run again first: every shard should have no runs left, since the evaluation scores whatever has finished. `evaluate_qiskit_qtl.py` evaluates every configuration. The configurations of a study, with the values each cell varies, its folds, and each fold's backbone, are listed in `data/results/studies/<name>.json`, written when the study starts, and every analysis tool takes `--study <name>` to read only those (section 5): `results_table.py` ranks the cells on validation, `compare_configurations.py --reference <config_id>` compares every cell with one reference, and `visualize_study.py` draws the study figures.

   ```bash
   uv run scripts/metrics/results_table.py --study lr_search
   uv run scripts/metrics/compare_configurations.py --reference <config_id> --study lr_search
   uv run scripts/viz/visualize_study.py --study lr_search
   ```

A study file belongs to its results: changing a study file, or running it after the backbones were selected again, under the same name is refused, so give a changed study a new name.

### 5. Evaluation, Report, and Figures

```bash
# val_results.json and test_results.json per configuration, holding the runs of
# every fold (each run on its fold's validation cohort and on the test cohort)
uv run scripts/metrics/evaluate_ctl.py
uv run scripts/metrics/evaluate_qiskit_qtl.py
uv run scripts/metrics/evaluate_qiskit_qtl.py --config <config_id>   # one configuration only

# Comparative report: mean and std over every fold and seed on test, then
# validation, with the spread across seeds and across folds, the seed selected
# on validation (best fold-averaged AUC-ROC, then F1, then lowest log loss)
# scored on test as the ensemble of its fold models, and the per-seed ensemble
# over every seed. A paradigm with several configurations needs --config, or a
# --study / --where that leaves one.
uv run scripts/metrics/generate_improvement_report.py
uv run scripts/metrics/generate_improvement_report.py --config qiskit_qtl=<config_id> --output <file>

# Many configurations in one table, ranked on validation: per metric the mean
# over seeds (each averaged over its folds) with its 95% t interval, the seed
# and fold spreads, collapsed-run counts, and circuit and trainable weight
# counts; --test adds the test columns (never a sort key)
uv run scripts/metrics/results_table.py --study lr_search
uv run scripts/metrics/results_table.py --paradigm qiskit_qtl --where ansatz=paper --test --csv table.csv

# Two configurations seed by seed, each seed averaged over its folds: wins,
# Hodges-Lehmann estimate with interval, Wilcoxon p-values (raw and
# Holm-adjusted), on test and validation; --patients adds per-patient metrics
# with a bootstrap interval over the patients
uv run scripts/metrics/compare_configurations.py <config_id> <other_config_id>
uv run scripts/metrics/compare_configurations.py <config_id> <other_config_id> --patients

# Every selected configuration against one reference, on validation (--test adds
# test), Holm-adjusted over every (configuration, metric) test of a cohort;
# writes data/results/metrics/comparisons/<reference>_reference.json
uv run scripts/metrics/compare_configurations.py --reference <config_id> --study lr_search --metrics auc f1_score

# Per configuration: metric distributions, ROC curves, and the ROC curve and
# confusion matrix of the seed selected on validation (its fold ensemble)
uv run scripts/viz/visualize_baselines.py
uv run scripts/viz/visualize_ctl.py
uv run scripts/viz/visualize_qiskit_qtl.py

# Loss curves from the histories, and the metrics of all configurations side by side
uv run scripts/viz/visualize_loss.py
uv run scripts/viz/visualize_comparison.py

# Study figures, on validation (--test adds test): per configuration, of any
# paradigm, the metric of every seed and fold with the seed and fold means (one
# colour scale for the selection, each fold's backbone outlined for a
# baseline); for the quantum configurations, the heatmap over qubits and
# layers, the metric against the circuit learning rate and weight count, and
# each Ansatz with and without re-uploading, with every seed's value
uv run scripts/viz/visualize_study.py --study lr_search
uv run scripts/viz/visualize_study.py --paradigm baseline

# Figures of a comparison against a reference: every seed's paired difference,
# and with --patients the bootstrap distribution of the patient-level difference
uv run scripts/viz/visualize_study.py --comparison data/results/metrics/comparisons/<reference>_reference.json
```

A configuration's results are over every fold and seed. The test numbers come in two forms: the mean over the fold models (each fold's model scored on the test cohort), and the ensemble, where each seed's fold models average their test probabilities and the metric is computed per seed. On validation, each fold's runs are scored on that fold's patients, so the patient-level comparison pools the folds: every dev patient counts once, from the fold that validated it.

Intervals over seeds treat the seeds as the replicates: each seed is first averaged over its folds, because the folds share their training patients and every configuration sees the same folds. They measure seed noise on these patients; the patient bootstrap (`--patients`) measures patient noise. Choose among configurations on validation and look at test only for the ones you keep.

Choosing configurations (`list_runs.py`, the report, the table, the comparison, and every figure script):

- `--study <name>`: the configurations of a study.
- `--where field=value[,value...]` (repeatable): fields of the run specification, for example `--where ansatz=paper,trainable_zz --where reupload=true`; values are matched as the specification stores them (`--where quantum_lr=1e-2` matches `0.01`). A condition on a field a paradigm cannot set, such as `ansatz` for the baseline, leaves that paradigm unfiltered; `--paradigm` restricts the paradigms (table, comparison, and the comparison, loss, and study figures).

Options of the figure scripts:

- `--production` (comparison and loss): short presentation names, set in `src/dementia_boost/viz/display_names.py`, written as `*_production.png`. Two configurations with the same name are told apart by the fields that differ between them. Without it, legends name each configuration by the fields that vary within the drawn selection.
- `--svg`, `--pdf` (all): also write the figures as vector files next to the PNGs (the loss script only for its comparison).
- `--exclude <config_id> ...` (comparison, loss, and study): leave configurations out; the figures keep their names.

### 6. Circuit Diagnostic (no training)

```bash
# Trainability of every embedding and variational block at random initial weights:
# input spread and sensitivity, gradient scale and variance at 4, 6, 8, 10 qubits.
# Writes data/results/diagnostics/trainability.json and prints a Markdown table.
uv run scripts/analysis/trainability.py
uv run scripts/analysis/trainability.py --qubits 4 6 --draws 10   # quicker
```

---

## References

1. **Bhowmik, S., Perciano, T., & Thapliyal, H. (2025).** _Quantum Transfer Learning to Boost Dementia Detection_. Proceedings of the Great Lakes Symposium on VLSI 2025, 849–853.
2. **Marcus, D. S. et al. (2007).** _Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI Data in Young, Middle Aged, Nondemented and Demented Older Adults_. Journal of Computer Assisted Tomography, 31(6), 1498–1504.
3. Complete bibliography available in `docs/qtl_research_goals_activities.md`.
