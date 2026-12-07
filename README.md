# SYNTHETIC_DATA

**Synthetic tabular healthcare data generation under controlled data corruption**  
CAP6614 — Group 10 Research Project

## Overview

This repository investigates how corruption in tabular training data affects the quality of synthetic records produced by generative models. The main diffusion-based component is an **unconditional Tabular Denoising Diffusion Probabilistic Model (TabDDPM)** implemented in PyTorch. The group notebook also integrates baseline generators and a common corruption-and-evaluation framework.

The project uses the **CDC Diabetes Health Indicators** dataset (UCI Machine Learning Repository, dataset ID `891`), derived from the 2015 Behavioral Risk Factor Surveillance System (BRFSS). The working table has **253,680 records and 22 columns**, including `Diabetes_012`. It contains **3 numerical features** (`BMI`, `MentHlth`, and `PhysHlth`) and **19 categorical features** under the project's feature-role convention.

> **Scope:** These are survey-derived observations, not independently verified clinical diagnoses. Synthetic records should not be treated as actual patients or as medically validated observations.

## Research objectives

1. Examine how training-data corruption affects the statistical behavior of generated tabular healthcare data.
2. Implement mixed-type diffusion that handles continuous and categorical attributes separately.
3. Compare TabDDPM against the original-data resampling baseline, CTGAN, TVAE, and selected variants configured in the team notebook.
4. Measure the anomaly rate of generated records using an Isolation Forest fitted on clean reference data.
5. Assess whether observed outcomes vary across corruption mechanisms, probabilities, and repeated trials.

## Repository structure

```text
SYNTHETIC_DATA/
├── CAP6614_Project_Group10_FV.ipynb   # Team pipeline and experiment configuration
├── tabddpm_generator.py             # Standalone TabDDPM trainer and sampler
└── README.md                        # Project documentation
```

## Mathematical methodology

### 1. Numerical preprocessing and Gaussian diffusion

`StandardScaler` is fitted to the input DataFrame's numerical columns. Categorical attributes are encoded using `OrdinalEncoder`; the fitted encoder and scaler are used to reconstruct output columns after sampling. The standalone module accepts either clean or externally corrupted input, and does **not** introduce dataset corruption itself.

For a standardized continuous feature vector $x_0$, Gaussian forward diffusion samples

$$
\begin{aligned}
q(x_t\mid x_0)&=\mathcal N\big(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I\big),\\
x_t&=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,
\end{aligned}
$$

where $\varepsilon\sim\mathcal N(0,I)$, $\alpha_t=1-\beta_t$, and $\bar\alpha_t=\prod_{s=1}^t\alpha_s$. The implementation uses a **cosine noise schedule** with **1,000 timesteps by default**. The numerical denoiser predicts the injected noise and is trained using mean squared error:

$$
\mathcal L_{\mathrm{num}}=\mathbb E\big[\|\varepsilon-\varepsilon_\theta(x_t,t)\|_2^2\big].
$$

### 2. Categorical multinomial diffusion

For categorical feature $j$ with $K_j$ states, forward diffusion mixes the original one-hot category with a uniform categorical distribution:

$$
q(x_t^{(j)}\mid x_0^{(j)})
=\operatorname{Cat}\left(\bar\alpha_t\operatorname{onehot}(x_0^{(j)})+
\frac{1-\bar\alpha_t}{K_j}\mathbf 1\right).
$$

The categorical pathway uses a log-one-hot representation internally. The network predicts **categorical logits** grouped by feature, and per-feature log-softmax produces estimated original-category distributions. The reverse process uses the known transition kernels to obtain categorical reverse distributions. The training loss implements a **stochastic variational-bound formulation**: a KL-divergence term for timesteps above zero, a reconstruction/negative-log-likelihood term at timestep zero, and a prior term. The code includes a branch-specific categorical loss implementation designed to avoid invalid unused backward branches at $t=0$.

### 3. Denoising architecture and synthesis

The standalone `tabddpm_generator.py` implementation uses a time-conditioned MLP with **two 256-unit hidden layers**, **128-dimensional sinusoidal timestep features**, and a head whose output size equals the combined numerical-plus-categorical representation. It performs unconditional joint modeling: `Diabetes_012` is among the generated categorical attributes, rather than supplied as a conditioning label.

The combined objective is

$$
\mathcal L=\mathcal L_{\mathrm{num}}+\mathcal L_{\mathrm{cat}}.
$$

Training uses AdamW (default learning rate `0.001`, weight decay `0.0`, batch size `256`, seed `42`, and `100` epochs in the notebook). Synthetic data are drawn through stochastic reverse diffusion, then numerical columns are inverse-scaled and categorical columns inverse-encoded. **The generator deliberately does not clip, round, repair, or score synthetic outputs.** This preserves generated anomalies for downstream assessment.

## Contribution and division of responsibilities

The TabDDPM component was developed as the project's diffusion-based generation contribution (Leonardo's block in the team notebook). It provides:

- A standalone PyTorch implementation of mixed Gaussian/multinomial diffusion and the denoising network.
- A reusable `train_tab_ddpm_generator(dataset, ...)` interface that returns a callable `generate(num_rows)` function, compatible with the team's generator framework.
- Dataset/schema/configuration-aware checkpoint directories, model and optimizer state persistence, RNG-state restoration for resumption, per-epoch loss logging, and optional synthetic CSV export.
- Strict input checks and finite-value validation, rather than silently imputing or repairing corrupted records.

The surrounding notebook separates **dataset loading and corruption injection (Thomas)**, **comparison generators and the Isolation Forest evaluator (Scott)**, and **experiment orchestration and results aggregation (Agnes)**. This work builds on the diffusion-model literature rather than claiming invention of TabDDPM. The code records upstream commit `b476257dd460b778ba09eb97f7a51d6490fa17f8` as a provenance/reference identifier, but runs as a standalone local implementation without cloning an upstream repository.

## Experimental design

The team notebook defines the following **configured** experiments; configuration does not itself establish that runs completed successfully.

| Dimension | Notebook configuration |
|---|---|
| Dataset | UCI ID `891`, with the evaluation runner sampling 1,000 records (`random_state=42`) |
| Corruption levels | 0%, 5%, 10%, 15%, 20%, 25% |
| Active corruption mechanisms | Single-row random valid-value substitution; whole-row random valid-value substitution; per-cell default-value substitution |
| Active generators | Original-data resampling, Fast CTGAN, Fast TVAE, TabDDPM |
| Synthetic records per evaluation run | 500 |
| Repetitions | 2 |
| Evaluator | Isolation Forest trained on clean reference data; metric is fraction predicted anomalous |

The runner reuses one corrupted table across generators for the same repetition/mechanism/level combination. Its configured design comprises **144 generator-level runs** (2 repetitions × 3 mechanisms × 6 levels × 4 generators), before accounting for failures. The notebook contains other generator and corruptor definitions that are currently commented out of the active evaluation configuration.

The **500 synthetic rows per evaluation run** should not be confused with the separately defined TabDDPM integration test, which requests **5,000** rows after applying 10% single-row random-valid-value corruption. In the checked-in notebook, that integration test is defined as a function; it is not invoked in the saved cells.

### Results and reporting status

**No completed quantitative evaluation results are committed in the current repository.** The checked-in notebook includes code to write `results.csv` and `results_summary.csv`, but neither file is present in the repository, and its evaluation cell has no saved output. Consequently, the repository does **not** yet support claims that TabDDPM outperforms the baselines, decreases the anomaly rate, or is robust to a specified level of corruption.

After a successful run, report at least:

- Anomaly-rate mean and standard deviation by generator, corruption type, and corruption level.
- The number of successful and failed runs (the runner records `has_error`).
- Training curves from `training_losses.csv`, alongside training configuration and checkpoint identity.
- The limitations of Isolation Forest anomaly rate as a proxy for synthetic-data fidelity; it is not a comprehensive utility, privacy, or clinical-validity assessment.

## Reproducibility

### Requirements

- Python 3.10+ recommended (the project was developed in Google Colab).
- A CUDA-enabled GPU is recommended for TabDDPM training; CPU execution is supported but can be slow.
- Core standalone generator packages: `torch`, `numpy`, `pandas`, `scikit-learn`.
- For the **full notebook**: `ucimlrepo`, `ctgan`, `sdv`, `matplotlib`, `seaborn`, `scipy`, `google-colab`, and optionally `colablinter` and `ruff`.

The repository does not currently pin a tested dependency lockfile. Record package versions and hardware with each published experiment.

### A. Standalone TabDDPM example

In Colab or a Python environment with the repository files available:

```bash
pip install torch numpy pandas scikit-learn ucimlrepo
```

```python
import pandas as pd
from ucimlrepo import fetch_ucirepo
from tabddpm_generator import train_tab_ddpm_generator

source = fetch_ucirepo(id=891)
df = pd.concat([source.data.targets, source.data.features], axis=1)

# Use a smaller sample for an initial smoke test if desired.
train_df = df.sample(n=1000, random_state=42)

# Use a new checkpoint directory for each dataset/configuration.
generate = train_tab_ddpm_generator(
    train_df,
    numerical_columns=("BMI", "MentHlth", "PhysHlth"),
    epochs=2,                # Smoke test only; not the 100-epoch experiment
    batch_size=256,
    timesteps=1000,
    seed=42,
    checkpoint_root="./tabddpm_runs",
)

synthetic = generate(100, seed=42, output_csv="./synthetic_smoke_test.csv")
print(synthetic.shape)
print(synthetic.head())
```

For the project training configuration, change `epochs=2` to `epochs=100`, subject to available hardware and runtime. The input to the generator can be a corrupted DataFrame prepared upstream; corruption is intentionally outside this module. Checkpoints and training-loss CSV files are written under the selected checkpoint root.

> **Checkpoint safety:** Only resume from checkpoint files you trust; PyTorch checkpoint deserialization may execute unsafe pickle content.

### B. Full group notebook

1. Open `CAP6614_Project_Group10_FV.ipynb` in Google Colab and make `tabddpm_generator.py` available in its current working directory (typically `/content`).
2. Install the notebook dependencies and select a GPU runtime when available.
3. **Correct the import issue in the checked-in Leonardo block before running it.** Replace:

   ```python
   from train_tab_ddpm_generator import train_tab_ddpm_generator
   ```

   with:

   ```python
   from tabddpm_generator import train_tab_ddpm_generator as train_standalone_tabddpm
   ```

   Then update the call **inside the notebook's wrapper function** from `sampler = train_tab_ddpm_generator(...)` to `sampler = train_standalone_tabddpm(...)`. This avoids both the missing-module error and accidental self-recursion because the wrapper is also named `train_tab_ddpm_generator`.
4. Run the data-loading, corruption, generator, and runner definitions in notebook order.
5. Review the `generator_trainers`, `corruptors`, `corruption_levels`, `repetitions`, and `RUN_FULL_EVALUATION` settings before starting the costly experiment sweep. As committed, `RUN_FULL_EVALUATION = True`.
6. Save the emitted `results.csv`, `results_summary.csv`, synthetic CSVs, checkpoint directories, and training-loss logs outside the ephemeral Colab runtime. The notebook's results-saving function attempts to download the two results CSVs.
7. Inspect `has_error` before calculating or interpreting performance comparisons. Re-run failed conditions after identifying the cause; do not silently discard them.

**Reproducibility caution:** The configured runner fits generators on a 1,000-record subsample of the fetched data. Do not describe those results as full-dataset TabDDPM experiments. The notebook's saved output currently shows an import failure in the TabDDPM integration block, so a clean end-to-end run of the checked-in version has **not** been demonstrated.

## Limitations

- No held-out utility benchmark, clinical validation, formal membership-inference audit, or privacy guarantee is provided by the current repository.
- TabDDPM's `Diabetes_012` is modeled jointly, not generated conditional on a specified class.
- Synthetic numerical outputs are not constrained to original integer/range rules; downstream validation is necessary if such constraints matter.
- The runner's anomaly fraction depends on the clean reference distribution, Isolation Forest settings, and sample size; it is not equivalent to overall synthetic-data quality.
- Training and sampling time increase substantially with the 1,000-step diffusion process and the number of experimental conditions.

## References

1. Kotelnikov, A., Baranchuk, D., Rubachev, I., and Babenko, A. **TabDDPM: Modelling Tabular Data with Diffusion Models.** ICML, 2023. [Paper](https://arxiv.org/abs/2209.15421) · [Authors' implementation](https://github.com/yandex-research/tab-ddpm).
2. UCI Machine Learning Repository. **CDC Diabetes Health Indicators** (dataset ID 891). [Dataset](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators).

## Attribution

CAP6614 Group 10. Refer to the team notebook for the component-level division of work. Add the team's preferred names, institution attribution, license, and citation metadata before publication.
