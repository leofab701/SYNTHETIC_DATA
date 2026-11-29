"""Reusable TabDDPM training + synthetic-data generation for the Group103 project.

This module implements only Leonardo's generator. It does not corrupt input data,
score synthetic records, clip generated values, or evaluate error propagation.

Dependencies: torch, numpy, pandas, scikit-learn. No Git repository or downloads.
This standalone implementation targets the Group103 unconditional TabDDPM configuration.

Example
-------
    from tabddpm_generator import train_tab_ddpm_generator
    generate = train_tab_ddpm_generator(
        corrupted_df, epochs=100,
        checkpoint_root='/content/drive/MyDrive/tabddpm_runs',
    )
    synthetic_df = generate(5000, output_csv='/content/drive/MyDrive/synthetic.csv')

The returned generator is compatible with the team assembly's Callable[[int], DataFrame].
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

OFFICIAL_COMMIT = "b476257dd460b778ba09eb97f7a51d6490fa17f8"
PATCH_ID = "robust_categorical_loss_v1"
DEFAULT_NUMERICAL = ("BMI", "MentHlth", "PhysHlth")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def _schema_fingerprint(df: pd.DataFrame, numerical_columns: tuple[str, ...]) -> str:
    """Dataset-specific identity including values, column order, dtypes and feature roles.

    This is separate from _dataset_hash, which stays compatible with the
    100-epoch checkpoint created by the original Group103 notebook.
    """
    schema = {
        "columns": [str(c) for c in df.columns],
        "dtypes": [str(d) for d in df.dtypes],
        "numerical_columns": list(numerical_columns),
    }
    h = hashlib.sha256(json.dumps(schema, sort_keys=True).encode("utf-8"))
    h.update(_dataset_hash(df).encode("ascii"))
    return h.hexdigest()


def _dataset_hash(df: pd.DataFrame) -> str:
    # Matches the checkpoint digest in Group103's successful 100-epoch notebook.
    values = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


# --- Standalone numerical and categorical diffusion engine ---
# This project implementation uses PyTorch directly. No TabDDPM package,
# Git checkout, subprocess, or downloads are needed at runtime.
import math
import torch.nn as nn
import torch.nn.functional as F


def _time_features(t, dim=128):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    angle = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat((angle.cos(), angle.sin()), dim=1)


class _MLPBlock(nn.Module):
    def __init__(self, left, right):
        super().__init__()
        self.linear = nn.Linear(left, right)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.0)

    def forward(self, z):
        return self.dropout(self.activation(self.linear(z)))


class _MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.blocks = nn.ModuleList([_MLPBlock(128, 256), _MLPBlock(256, 256)])
        self.head = nn.Linear(256, width)

    def forward(self, z):
        for block in self.blocks:
            z = block(z)
        return self.head(z)


class MLPDiffusion(nn.Module):
    """Unconditional MLP denoiser with checkpoint-compatible parameter names."""
    def __init__(self, d_in, num_classes=0, is_y_cond=False, rtdl_params=None, dim_t=128):
        super().__init__()
        if is_y_cond or num_classes != 0 or dim_t != 128:
            raise ValueError('Standalone module currently supports the validated unconditional MLP only')
        layers = (rtdl_params or {}).get('d_layers', [256, 256])
        if layers != [256, 256]:
            raise ValueError('Only checkpoint-compatible [256, 256] hidden layers are supported')
        self.mlp = _MLP(d_in)
        self.proj = nn.Linear(d_in, dim_t)
        self.time_embed = nn.Sequential(nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))

    def forward(self, x, t, y=None):
        return self.mlp(self.proj(x) + self.time_embed(_time_features(t)))


def _schedule(n):
    def a(s):
        return math.cos(((s + 0.008) / 1.008) * math.pi / 2) ** 2
    betas = np.array([min(1 - a((i + 1) / n) / a(i / n), 0.999) for i in range(n)])
    return 1 - betas


def _gather(v, t):
    return v.gather(0, t).reshape(-1, 1)


class GaussianMultinomialDiffusion(nn.Module):
    """Self-contained mixed tabular diffusion; reproduces the Group103 checkpoint layout.

    Gaussian noise-prediction MSE for continuous features and multinomial
    variational training for categorical features. The categorical t=0 loss
    is evaluated separately to avoid invalid unused backward branches.
    """
    def __init__(self, num_classes, num_numerical_features, denoise_fn,
                 num_timesteps=1000, gaussian_loss_type='mse',
                 gaussian_parametrization='eps', multinomial_loss_type='vb_stochastic',
                 parametrization='x0', scheduler='cosine', device='cpu'):
        super().__init__()
        if (gaussian_loss_type, gaussian_parametrization, multinomial_loss_type, parametrization, scheduler) != (
            'mse', 'eps', 'vb_stochastic', 'x0', 'cosine'):
            raise ValueError('Only the validated Group103 configuration is supported')
        self.num_numerical_features = int(num_numerical_features)
        self.num_classes = np.asarray(num_classes, dtype=np.int64)
        self.num_timesteps = num_timesteps
        self._denoise_fn = denoise_fn
        self.slices_for_classes = []
        start = 0
        for k in self.num_classes:
            self.slices_for_classes.append(slice(start, start + int(k)))
            start += int(k)
        self.register_buffer('Lt_history', torch.zeros(num_timesteps))
        self.register_buffer('Lt_count', torch.zeros(num_timesteps))
        # The two tensors below were not saved in the upstream checkpoint state.
        self.num_classes_expanded = torch.tensor(np.repeat(self.num_classes, self.num_classes), device=device)
        self.offsets = torch.tensor(np.r_[0, np.cumsum(self.num_classes)], device=device)
        alpha = torch.from_numpy(_schedule(num_timesteps).copy()).to(torch.float64)
        cp = alpha.cumprod(dim=0)
        prev = torch.cat((torch.ones(1, dtype=torch.float64), cp[:-1]))
        next_cp = torch.cat((cp[1:], torch.zeros(1, dtype=torch.float64)))
        beta = 1 - alpha
        post_var = beta * (1 - prev) / (1 - cp)
        # Keep non-buffer Gaussian sampling constants, consistent with original.
        self.posterior_variance = post_var.float().to(device)
        self.posterior_log_variance_clipped = torch.log(torch.cat((post_var[1:2], post_var[1:]))).float().to(device)
        self.posterior_mean_coef1 = (beta * prev.sqrt() / (1 - cp)).float().to(device)
        self.posterior_mean_coef2 = ((1 - prev) * alpha.sqrt() / (1 - cp)).float().to(device)
        def buffer(name, value):
            self.register_buffer(name, value.float().to(device))
        buffer('alphas', alpha)
        buffer('log_alpha', alpha.log())
        buffer('log_1_min_alpha', torch.log1p(-alpha))
        buffer('log_1_min_cumprod_alpha', torch.log1p(-cp))
        buffer('log_cumprod_alpha', cp.log())
        buffer('alphas_cumprod', cp)
        buffer('alphas_cumprod_prev', prev)
        buffer('alphas_cumprod_next', next_cp)
        buffer('sqrt_alphas_cumprod', cp.sqrt())
        buffer('sqrt_one_minus_alphas_cumprod', (1 - cp).sqrt())
        buffer('sqrt_recip_alphas_cumprod', cp.rsqrt())
        buffer('sqrt_recipm1_alphas_cumprod', (1 / cp - 1).sqrt())

    def _onehot_log(self, categories):
        chunks = [F.one_hot(categories[:, i].long(), int(k)).float()
                  for i, k in enumerate(self.num_classes)]
        return torch.cat(chunks, dim=1).clamp(min=1e-30).log()

    def _categorical_draw(self, log_prob):
        cats = []
        for sl in self.slices_for_classes:
            # Gumbel-max sampling from each feature's categorical distribution.
            u = torch.rand_like(log_prob[:, sl]).clamp(min=1e-30, max=1 - 1e-7)
            cats.append((log_prob[:, sl] - (-u.log()).log()).argmax(dim=1))
        return self._onehot_log(torch.stack(cats, dim=1))

    def _q_cat(self, log_x, t, one_step=False):
        a = _gather(self.log_alpha if one_step else self.log_cumprod_alpha, t)
        b = _gather(self.log_1_min_alpha if one_step else self.log_1_min_cumprod_alpha, t)
        return torch.logaddexp(log_x + a, b - self.num_classes_expanded.float().log())

    def _posterior(self, log_xstart, log_xt, t):
        prior = self._q_cat(log_xstart, (t - 1).clamp(min=0))
        prior = torch.where((t == 0).unsqueeze(1), log_xstart, prior)
        score = prior + self._q_cat(log_xt, t, one_step=True)
        normalized = torch.empty_like(score)
        for sl in self.slices_for_classes:
            normalized[:, sl] = score[:, sl] - torch.logsumexp(score[:, sl], dim=1, keepdim=True)
        return normalized

    def _predict_cat(self, logits, log_xt, t):
        log_start = torch.empty_like(logits)
        for sl in self.slices_for_classes:
            log_start[:, sl] = F.log_softmax(logits[:, sl], dim=1)
        return self._posterior(log_start, log_xt, t)

    def compute_Lt(self, model_out, log_x_start, log_x_t, t, out_dict, detach_mean=False):
        # Robust branch-specific loss: never build the unused t=0 KL graph.
        zero = t == 0
        loss = model_out.new_zeros((len(t),))
        if bool(zero.any()):
            ix = zero.nonzero(as_tuple=True)[0]
            pred = self._predict_cat(model_out[ix], log_x_t[ix], t[ix])
            if detach_mean:
                pred = pred.detach()
            nll = -(log_x_start[ix].exp() * pred).sum(dim=1)
            loss = loss.index_copy(0, ix, nll)
        if bool((~zero).any()):
            ix = (~zero).nonzero(as_tuple=True)[0]
            truth = self._posterior(log_x_start[ix], log_x_t[ix], t[ix])
            pred = self._predict_cat(model_out[ix], log_x_t[ix], t[ix])
            if detach_mean:
                pred = pred.detach()
            kl = (truth.exp() * (truth - pred)).sum(dim=1)
            loss = loss.index_copy(0, ix, kl)
        if not bool(torch.isfinite(loss).all()):
            raise FloatingPointError('Non-finite categorical loss')
        return loss

    def mixed_loss(self, x, out_dict):
        b = len(x)
        t = torch.randint(self.num_timesteps, (b,), device=x.device)
        num = x[:, :self.num_numerical_features]
        cats = x[:, self.num_numerical_features:]
        eps = torch.randn_like(num)
        noisy_num = _gather(self.sqrt_alphas_cumprod, t) * num + _gather(self.sqrt_one_minus_alphas_cumprod, t) * eps
        log_x = self._onehot_log(cats)
        log_noisy = self._categorical_draw(self._q_cat(log_x, t))
        denoised = self._denoise_fn(torch.cat((noisy_num, log_noisy), dim=1), t)
        gauss = (denoised[:, :self.num_numerical_features] - eps).square().mean(dim=1).mean()
        logits = denoised[:, self.num_numerical_features:]
        kl_prior_log = self._q_cat(log_x, torch.full_like(t, self.num_timesteps - 1))
        uniform_log = -self.num_classes_expanded.float().log()
        prior = (kl_prior_log.exp() * (kl_prior_log - uniform_log)).sum(dim=1)
        # Uniform timestep proposal: weight each KL term by 1/p(t) = T.
        cat = (self.compute_Lt(logits, log_x, log_noisy, t, out_dict) * self.num_timesteps + prior).mean() / len(self.num_classes)
        return cat, gauss

    @torch.no_grad()
    def sample_all(self, num_samples, batch_size, y_dist=None, ddim=False):
        if ddim:
            raise NotImplementedError('Use standard stochastic sampling for validated configuration')
        device = self.log_alpha.device
        samples = []
        for offset in range(0, num_samples, batch_size):
            b = min(batch_size, num_samples - offset)
            num = torch.randn(b, self.num_numerical_features, device=device)
            cat = self._categorical_draw(torch.zeros(b, int(sum(self.num_classes)), device=device))
            for time_index in reversed(range(self.num_timesteps)):
                t = torch.full((b,), time_index, device=device, dtype=torch.long)
                pred = self._denoise_fn(torch.cat((num, cat), dim=1), t)
                out_num = pred[:, :self.num_numerical_features]
                # Gaussian ancestral reverse transition with epsilon prediction.
                x0 = _gather(self.sqrt_recip_alphas_cumprod, t) * num - _gather(self.sqrt_recipm1_alphas_cumprod, t) * out_num
                mean = _gather(self.posterior_mean_coef1, t) * x0 + _gather(self.posterior_mean_coef2, t) * num
                if time_index:
                    var = (1 - _gather(self.alphas, t)).sqrt()
                    num = mean + var * torch.randn_like(num)
                else:
                    num = mean
                cat = self._categorical_draw(self._predict_cat(pred[:, self.num_numerical_features:], cat, t))
            cat_out = []
            for sl in self.slices_for_classes:
                cat_out.append(cat[:, sl].argmax(dim=1))
            samples.append(torch.cat((num, torch.stack(cat_out, dim=1).float()), dim=1).cpu())
        output = torch.cat(samples, dim=0)
        return output, torch.zeros(num_samples, dtype=torch.long)


def _require_input(data: pd.DataFrame, numerical_columns: tuple[str, ...]):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame")
    if data.empty or not data.columns.is_unique:
        raise ValueError("dataset must be nonempty with unique column names")
    if not all(isinstance(c, str) and c for c in data.columns):
        raise ValueError("Column names must be nonempty strings")
    if not numerical_columns or len(set(numerical_columns)) != len(numerical_columns):
        raise ValueError("numerical_columns must contain unique column names")
    missing = [column for column in numerical_columns if column not in data.columns]
    if missing:
        raise ValueError(
            f"Numerical columns missing from input: {missing}. "
            "If the dataset schema changed, pass numerical_columns=(...) "
            "with the actual continuous features."
        )
    categorical_columns = [c for c in data.columns if c not in numerical_columns]
    if not categorical_columns:
        raise ValueError("At least one categorical feature is required")
    if data.isna().any().any():
        raise ValueError("Missing input values are not supported; do not silently impute corruption")
    numeric = data.loc[:, numerical_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("Numerical input contains NaN or infinite values")
    # Ordinal encoding treats all other columns as *categories*. A new
    # fractional-valued column is likely continuous and must be classified
    # explicitly rather than silently treated as a huge categorical variable.
    for column in categorical_columns:
        series = data[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"Categorical column {column!r} has non-finite values")
            if not np.all(values == np.floor(values)):
                raise ValueError(
                    f"Column {column!r} has fractional values but is not in "
                    "numerical_columns. Add it to numerical_columns=(...) "
                    "if it is a continuous feature."
                )
        elif series.map(lambda v: isinstance(v, (list, tuple, dict, set))).any():
            raise ValueError(f"Unsupported nested values in column {column!r}")
    return categorical_columns


def train_tab_ddpm_generator(
    dataset: pd.DataFrame,
    *,
    epochs: int = 100,
    checkpoint_dir: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    numerical_columns: tuple[str, ...] = DEFAULT_NUMERICAL,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    timesteps: int = 1000,
    seed: int = 42,
    sample_batch_size: int = 100,
    device: str | torch.device | None = None,
) -> Callable[[int], pd.DataFrame]:
    """Fit/resume unconditional TabDDPM and return ``generate(num_rows)``.

    Inputs can be clean or corrupted; no comparison or cleaning is performed.
    All output numerical values are inverse-scaled, *not* clipped or rounded.
    For automatic dataset-isolated checkpointing, pass checkpoint_root. Each
    distinct dataset, schema and training configuration gets a separate folder. For an existing
    checkpoint, pass checkpoint_dir explicitly. The 100-epoch ``clean_robust``
    checkpoint may be reusable if its
    complete model-state tensor keys and shapes match this implementation.
    Strict loading intentionally rejects incompatible checkpoints.

    Only load checkpoints you created/trust: PyTorch checkpoint loading uses
    pickle-compatible deserialization.
    """
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not isinstance(sample_batch_size, int) or sample_batch_size < 1:
        raise ValueError("sample_batch_size must be positive")
    if not isinstance(timesteps, int) or timesteps < 2:
        raise ValueError("timesteps must be at least 2")
    if checkpoint_root is not None and checkpoint_dir is not None:
        raise ValueError("Pass checkpoint_root OR checkpoint_dir, not both")
    numerical_columns = tuple(numerical_columns)
    category_columns = _require_input(dataset, numerical_columns)
    original_columns = list(dataset.columns)
    data = dataset.copy(deep=True)
    digest = _dataset_hash(data)
    fingerprint = _schema_fingerprint(data, numerical_columns)
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    mlp_class = MLPDiffusion
    diffusion_class = GaussianMultinomialDiffusion
    commit = OFFICIAL_COMMIT
    _seed_everything(seed)

    encoder = OrdinalEncoder(dtype=np.int64)
    x_cat = encoder.fit_transform(data[category_columns]).astype(np.float32)
    category_sizes = [len(c) for c in encoder.categories_]
    scaler = StandardScaler()
    x_num = scaler.fit_transform(data[list(numerical_columns)].to_numpy(dtype=np.float32)).astype(np.float32)
    combined = np.concatenate([x_num, x_cat], axis=1)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(combined)),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    model = diffusion_class(
        num_classes=np.array(category_sizes),
        num_numerical_features=len(numerical_columns),
        denoise_fn=mlp_class(
            d_in=len(numerical_columns) + sum(category_sizes),
            num_classes=0, is_y_cond=False,
            rtdl_params={"d_layers": [256, 256], "dropout": 0.0},
            dim_t=128,
        ),
        num_timesteps=timesteps,
        gaussian_loss_type="mse", gaussian_parametrization="eps",
        multinomial_loss_type="vb_stochastic", parametrization="x0",
        scheduler="cosine", device=resolved_device,
    ).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    architecture = {
        "timesteps": timesteps, "batch_size": batch_size, "lr": learning_rate,
        "hidden_layers": [256, 256], "seed": seed,
    }
    checkpoint_path = None
    log_path = None
    if checkpoint_root is not None:
        # Isolate both datasets AND training configurations. Different diffusion
        # schedules or seeds should not compete for the same saved checkpoint.
        configuration = hashlib.sha256(
            json.dumps(architecture, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        checkpoint_dir = (
            Path(checkpoint_root).expanduser()
            / f"dataset_{fingerprint[:16]}_config_{configuration}"
        )
    if checkpoint_dir is not None:
        directory = Path(checkpoint_dir).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint_path = directory / "training_checkpoint.pt"
        log_path = directory / "training_losses.csv"
        print(f"TabDDPM checkpoint directory: {directory}")

    start_epoch = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
        if state.get("dataset_hash") != digest:
            raise RuntimeError(
                "Checkpoint dataset hash mismatch. Use checkpoint_root=... "
                "for automatic dataset-specific runs, or choose a new checkpoint_dir."
            )
        saved_fingerprint = state.get("schema_fingerprint")
        if saved_fingerprint is not None and saved_fingerprint != fingerprint:
            raise RuntimeError("Checkpoint column schema or feature roles differ")
        if saved_fingerprint is None:
            # Earlier Group103 checkpoints did not record feature roles.
            # Only permit their documented, known BRFSS schema.
            legacy_columns = [
                "Diabetes_012", "HighBP", "HighChol", "CholCheck", "BMI",
                "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
                "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
                "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth",
                "DiffWalk", "Sex", "Age", "Education", "Income",
            ]
            if original_columns != legacy_columns or numerical_columns != DEFAULT_NUMERICAL:
                raise RuntimeError(
                    "Legacy checkpoint lacks schema metadata and can only be "
                    "reused with the original Group103 BRFSS feature schema."
                )
        if state.get("repository_commit") != commit:
            raise RuntimeError("Checkpoint TabDDPM repository revision mismatch")
        if state.get("architecture") != architecture:
            raise RuntimeError("Checkpoint architecture/training configuration mismatch")
        if state.get("patch") != PATCH_ID:
            raise RuntimeError("Checkpoint was not saved with the validated robust categorical loss patch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        _restore_rng(state["rng"])
        start_epoch = int(state["epoch"])
        print(f"TabDDPM: resumed trusted checkpoint at epoch {start_epoch}")

    def _save_checkpoint(epoch: int) -> None:
        if checkpoint_path is None:
            return
        state = {
            "epoch": epoch, "dataset_hash": digest,
            "schema_fingerprint": fingerprint,
            "source_columns": original_columns,
            "numerical_columns": list(numerical_columns),
            "repository_commit": commit, "torch_version": torch.__version__,
            "architecture": architecture, "patch": PATCH_ID,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": _capture_rng(),
        }
        temp = checkpoint_path.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(checkpoint_path)
        metadata = {
            "epoch": epoch, "dataset_hash": digest,
            "schema_fingerprint": fingerprint, "repository_commit": commit,
            "patch": PATCH_ID, "architecture": architecture,
            "numerical_columns": list(numerical_columns),
            "categorical_columns": category_columns,
            "source_columns": original_columns,
            "category_sizes": category_sizes,
        }
        (checkpoint_path.parent / "generator_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        totals = [0.0, 0.0]
        start = time.perf_counter()
        for batch_index, (batch_cpu,) in enumerate(loader, start=1):
            batch = batch_cpu.to(resolved_device)
            optimizer.zero_grad(set_to_none=True)
            categorical_loss, numerical_loss = model.mixed_loss(batch, {})
            total_loss = categorical_loss + numerical_loss
            if not bool(torch.isfinite(total_loss)):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {batch_index}")
            total_loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                    raise FloatingPointError(
                        f"Non-finite gradient in {name} at epoch {epoch}, batch {batch_index}"
                    )
            optimizer.step()
            for name, parameter in model.named_parameters():
                if not bool(torch.isfinite(parameter).all()):
                    raise FloatingPointError(
                        f"Non-finite parameter {name} at epoch {epoch}, batch {batch_index}"
                    )
            totals[0] += float(categorical_loss.detach())
            totals[1] += float(numerical_loss.detach())

        n_batches = len(loader)
        row = {
            "epoch": epoch,
            "categorical_loss": totals[0] / n_batches,
            "numerical_loss": totals[1] / n_batches,
            "total_loss": sum(totals) / n_batches,
            "elapsed_minutes": (time.perf_counter() - start) / 60,
        }
        _save_checkpoint(epoch)
        if log_path is not None:
            if log_path.exists():
                log = pd.read_csv(log_path)
                log = log[log["epoch"] != epoch]
                log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
            else:
                log = pd.DataFrame([row])
            log.sort_values("epoch").to_csv(log_path, index=False)
        print(
            f"TabDDPM epoch {epoch}/{epochs}: "
            f"cat={row['categorical_loss']:.5f}, num={row['numerical_loss']:.5f} "
            f"(checkpoint {'saved' if checkpoint_path else 'disabled'})"
        )

    if start_epoch >= epochs:
        print(f"TabDDPM: checkpoint already trained to epoch {start_epoch}; sampling is ready")
    model.eval()

    def generate(
        num_rows: int, *, seed: int | None = None,
        output_csv: str | Path | None = None,
    ) -> pd.DataFrame:
        """Generate new synthetic rows without retraining or repairing the output."""
        if not isinstance(num_rows, int) or num_rows < 1:
            raise ValueError("num_rows must be a positive integer")
        rng_state = _capture_rng()
        try:
            if seed is not None:
                _seed_everything(seed)
            model.eval()
            with torch.no_grad():
                sampled, _ = model.sample_all(
                    num_samples=num_rows,
                    batch_size=min(sample_batch_size, num_rows),
                    y_dist=torch.ones(1, device=resolved_device),
                    ddim=False,
                )
            if sampled.shape != (num_rows, len(original_columns)):
                raise RuntimeError(f"Unexpected TabDDPM sample shape: {sampled.shape}")
            if not bool(torch.isfinite(sampled).all()):
                raise FloatingPointError("TabDDPM generated NaN or Inf values")
            sampled_np = sampled.detach().cpu().numpy()
            numerical = scaler.inverse_transform(sampled_np[:, :len(numerical_columns)])
            categorical = encoder.inverse_transform(sampled_np[:, len(numerical_columns):])
            # Preserve categorical types, including strings, instead of coercing all
            # features through NumPy column_stack.
            out = pd.concat(
                [pd.DataFrame(numerical, columns=numerical_columns),
                 pd.DataFrame(categorical, columns=category_columns)],
                axis=1,
            ).loc[:, original_columns]
            if output_csv is not None:
                destination = Path(output_csv).expanduser()
                destination.parent.mkdir(parents=True, exist_ok=True)
                out.to_csv(destination, index=False)
                print(f"TabDDPM: saved {len(out)} rows to {destination}")
            return out
        finally:
            _restore_rng(rng_state)

    return generate


def generate_tabddpm(
    dataset: pd.DataFrame,
    num_samples: int,
    *,
    output_path: str | Path | None = None,
    sampling_seed: int | None = None,
    **training_kwargs,
) -> pd.DataFrame:
    """One-call convenience wrapper around ``train_tab_ddpm_generator``."""
    generate = train_tab_ddpm_generator(dataset, **training_kwargs)
    return generate(num_samples, seed=sampling_seed, output_csv=output_path)


__all__ = ["train_tab_ddpm_generator", "generate_tabddpm"]
