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
├── requirements.txt                # Direct Python dependencies
├── LICENSES/TabDDPM-MIT.txt         # Upstream license notice
├── .gitignore                      # Excludes local data and generated artifacts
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
=\mathrm{Cat}\left(\bar\alpha_t\mathrm{onehot}(x_0^{(j)})+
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

The team notebook contains two explicitly distinguished experiment profiles. The original checked-in configuration remains the default; the optional report profile was reconstructed from the final report's Results section, Table 1, Table 2, and Section 5.2. The original execution logs are not committed, so the reconstruction is not a verified copy of the historical run configuration.

| Dimension | Configuration |
|---|---|
| Dataset | UCI ID 891; 1,000-record sample (random_state=42) |
| Corruption levels | 0%, 5%, 10%, 15%, 20%, 25% |
| Generated records per evaluation | 500 |
| Repetitions | 2 |
| Evaluator | Isolation Forest (contamination="auto", random_state=42), fitted once on clean sample |
| Metric | Fraction of generated records predicted anomalous |

| Profile | Generators | Corruptors | Configured runs |
|---|---|---|---:|
| `checked_in_144` (default) | Original, Fast CTGAN, Fast TVAE, TabDDPM | Single-row random value; whole-row random value; per-cell default value | 144 |
| `report_252_reconstructed` | Original, CTGAN, Fast CTGAN, TVAE, Fast TVAE, CopulaGAN, TabDDPM | Single-row random value; per-cell random value; single-row default value | 252 |

The runner seeds Python's random generator with a string combining repetition, corruptor name and corruption level name, corrupts once, and supplies the same corrupted table to every generator. Original resampling uses NumPy's default_rng(4). TabDDPM training uses seed 42; the standalone sampler accepts an optional inference seed. The notebook does not explicitly seed every comparison model, so exact numerical repeatability across environments is not guaranteed.

### Model configurations in the committed code

| Generator | Settings |
|---|---|
| Original | Direct resampling without training |
| CTGAN | 300 epochs; other library defaults |
| Fast CTGAN | 2 epochs; embedding 32; generator/discriminator (32,32); batch 100; pac 10 |
| TVAE | 300 epochs; embedding 128; compression/decompression (128,128) |
| Fast TVAE | 2 epochs; embedding 32; compression/decompression (32,32) |
| CopulaGAN | 500 epochs; enforce min/max; no rounding; other library defaults |
| TabDDPM | 100 epochs; batch 256; AdamW lr 0.001, weight decay 0; 1,000 cosine steps; hidden layers (256,256); time embedding 128; dropout 0; sample batch 100; seed 42 |

The notebook infers TabDDPM numerical feature roles from the input data unless explicitly supplied. The intended BRFSS roles are BMI, MentHlth, and PhysHlth as numerical, and the remaining 19 as categorical. The standalone example supplies these roles explicitly.

### Reported results

The final project report, *Investigating Error Propagation of Synthetic Data Generation* (CAP6614 Group 10, University of Central Florida), reports the following mean anomaly rates in Table 1 (36 runs listed per generator):

| Generator | Reported anomaly rate |
|---|---:|
| Original | 31.09% |
| CTGAN | 35.82% |
| Fast CTGAN | 65.71% |
| TVAE | 5.10% |
| Fast TVAE | 13.33% |
| CopulaGAN | 51.48% |
| TabDDPM | 69.13% |

The report finds no universal linear relationship between input corruption and output anomaly rate. Isolation Forest anomaly rates indicate distributional deviation, not directly verified error rates, clinical validity, or overall synthetic-data utility.

**Reproducibility disclosure:** The report's abstract and Methodology describe 144 runs, whereas its Results and Conclusion describe 252. Its corruption labels and some hyperparameters also differ from the checked-in notebook (for example, CopulaGAN is 500 epochs in code). The table above transcribes the report, not a new execution or independently verified benchmark. No historical results CSVs, environment lockfile, or checkpoints are committed. The optional profile enables a comparable sweep but does not guarantee reproduction of the reported values.

### Expected output files

- `results.csv`: run, repetition, generator, corruptor, corruption_level, evaluator, anomaly_level, has_error.
- `results_summary.csv`: mean and standard deviation of successful runs grouped by generator, corruptor and corruption probability.
- `production_tabddpm_runs/`: dataset-specific training checkpoints and training_losses.csv.
- `synthetic_outputs/`: generated TabDDPM CSV files.
- Notebook plots: anomaly rate by corruption level/type, generator comparison, and heatmap.

The separate TabDDPM integration test defines a 5,000-row generation after 10% single-row random-value corruption. It is not part of the 500-row evaluation sweep and is not invoked automatically.

## Reproducibility

### Requirements and installation

Python 3.10+ is recommended. Use Google Colab with a GPU runtime for the full notebook; CUDA is recommended for TabDDPM. A CPU is supported by the standalone generator but may be slow.

```bash
git clone https://github.com/leofab701/SYNTHETIC_DATA.git
cd SYNTHETIC_DATA
python -m pip install -r requirements.txt
```

The dependency manifest lists the direct packages required by the code. Exact original package versions were not captured; this is not a tested lockfile. Record the resolved versions (for example, with `python -m pip freeze`) and hardware for new runs. The full notebook uses Colab-provided helpers; standalone training does not require Google Colab.

**Mandatory Google Colab prerequisite:** Before running `CAP6614_Project_Group10_FV.ipynb`, download [tabddpm_generator.py](https://github.com/leofab701/SYNTHETIC_DATA/blob/main/tabddpm_generator.py) from this repository and upload it to the Colab runtime's working directory (normally `/content/`). Opening the notebook alone does not make this Python module available. Alternatively, clone the complete repository and change into its directory as described below. The module must be available before executing the Leonardo Block. Re-upload it after a runtime reset if necessary.

**Data preparation:** Internet access is needed for `fetch_ucirepo(id=891)`, which retrieves the public UCI CDC Diabetes Health Indicators dataset. The notebook concatenates its targets and features, then samples 1,000 rows with random_state=42. No local dataset files are required.

**Pretrained models and checkpoints:** No pretrained model is required. All learned generators train from the supplied data. TabDDPM creates its own dataset/schema/configuration-specific checkpoints and resumes from compatible local checkpoints when available. Start with an empty checkpoint directory for fresh training. No historical checkpoint is included.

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

### B. Full group notebook (main experiments)

In Google Colab, select a GPU runtime and open `CAP6614_Project_Group10_FV.ipynb`.

**Important: Upload `tabddpm_generator.py` before running the notebook.** The notebook imports this standalone module; without it, the Leonardo Block cannot run.

#### Option 1 — Manual upload

1. Download [tabddpm_generator.py](https://github.com/leofab701/SYNTHETIC_DATA/blob/main/tabddpm_generator.py) using GitHub's download raw file option, and download [requirements.txt](https://github.com/leofab701/SYNTHETIC_DATA/blob/main/requirements.txt).
2. In Colab, open the Files panel (folder icon on the left) and upload both files to `/content/` using the upload button. Keep their original filenames.
3. Run the following in a new setup cell **before** running the notebook's existing cells:

```python
%cd /content
%pip install -r requirements.txt
from pathlib import Path
assert Path("tabddpm_generator.py").is_file(), "Upload tabddpm_generator.py before running the notebook."
```

#### Option 2 — Clone the complete repository

Instead of manually uploading the files, run this setup cell:

```python
!git clone https://github.com/leofab701/SYNTHETIC_DATA.git
%cd SYNTHETIC_DATA
%pip install -r requirements.txt
```

Cloning provides both required files automatically. If already cloned, skip the clone command and change to the existing repository directory. Restart the runtime if requested after installation, restore the working directory, and verify that `tabddpm_generator.py` is still present. Colab runtime storage is temporary; if the files are lost, upload them again or re-clone.

#### Run the experiment

1. Skip the optional linting cell and redundant package-installation cell if dependencies are already installed.
2. Run Imports, Leonardo, Thomas, Scott, Full Assembly, and Agnes definitions in notebook order. The standalone TabDDPM import uses an alias to avoid recursive wrapper calls. Google Drive mounting is optional.
3. In the Agnes evaluation cell, select `EXPERIMENT_PROFILE = "checked_in_144"` for the original checked-in sweep, or `"report_252_reconstructed"` to run the separately documented report-style sweep.
4. For a quick end-to-end smoke test, set `TABDDPM_EPOCHS = 2` before training and reduce the runner's levels, repetitions and generator list before execution. Do not compare smoke-test numbers with the final report.
5. Set `RUN_FULL_EVALUATION = True` to run the selected sweep. Save the results CSVs, generated records and checkpoint directories outside the ephemeral runtime.
6. Check `has_error` before interpreting comparisons. Re-run failed conditions after identifying the cause. The full sweep is computationally expensive; a GPU and sufficient runtime are recommended.

The import correction and report-profile option were added for submission. No new full training/evaluation sweep has been performed to verify the patched notebook.

## Limitations

- No held-out utility benchmark, clinical validation, formal membership-inference audit, or privacy guarantee is provided by the current repository.
- TabDDPM's `Diabetes_012` is modeled jointly, not generated conditional on a specified class.
- Synthetic numerical outputs are not constrained to original integer/range rules; downstream validation is necessary if such constraints matter.
- The runner's anomaly fraction depends on the clean reference distribution, Isolation Forest settings, and sample size; it is not equivalent to overall synthetic-data quality.
- Training and sampling time increase substantially with the 1,000-step diffusion process and the number of experimental conditions.

## References and third-party notices

1. Kotelnikov, A., Baranchuk, D., Rubachev, I., and Babenko, A. **TabDDPM: Modelling Tabular Data with Diffusion Models.** ICML, 2023. [Paper](https://arxiv.org/abs/2209.15421) · [Authors' implementation](https://github.com/yandex-research/tab-ddpm).
2. UCI Machine Learning Repository. **CDC Diabetes Health Indicators** (dataset ID 891). [Dataset](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators).

3. Xu, L., Skoularidou, M., Cuesta-Infante, A., and Veeramachaneni, K. **Modeling Tabular Data using Conditional GAN.** NeurIPS, 2019. [Paper](https://arxiv.org/abs/1907.00503) · [CTGAN/TVAE implementation](https://github.com/sdv-dev/CTGAN).
4. Synthetic Data Vault (SDV). [Repository](https://github.com/sdv-dev/SDV) · [CopulaGAN documentation](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/copulagansynthesizer).
5. Liu, F. T., Ting, K. M., and Zhou, Z.-H. **Isolation Forest.** ICDM, 2008. [scikit-learn implementation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html).

The upstream TabDDPM MIT copyright and license notice at the recorded reference commit are preserved in [LICENSES/TabDDPM-MIT.txt](LICENSES/TabDDPM-MIT.txt). CTGAN/TVAE, SDV, scikit-learn and other dependencies are installed as external packages, not redistributed here; their respective licenses apply. See [CTGAN license](https://github.com/sdv-dev/CTGAN/blob/main/LICENSE) and [SDV repository](https://github.com/sdv-dev/SDV) for upstream terms. No new license is asserted for the team's original code.

## Attribution

**CAP6614 Group 10 — University of Central Florida.** Thomas Kern, Leonardo Sandoval, Agnes Sithole, Scott Stone. Project: *Investigating Error Propagation of Synthetic Data Generation*. See the Contribution and division of responsibilities section for component-level attribution.
