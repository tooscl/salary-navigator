"""Alternative quantile models for the frozen grouped salary experiment."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.benchmark_hourly_reliability import safe_prediction, weighted_quantiles
from utils.benchmark_hourly_salary import AG_MODELS, loss

try:
    from autogluon.core.callbacks import AbstractCallback
except ImportError:
    AbstractCallback = object


QUANTILES = (0.25, 0.50, 0.75)
AUTO_MODELS = {
    "LightGBM": "autogluon_lightgbm",
    "RandomForest": "autogluon_random_forest",
    "ExtraTrees": "autogluon_extra_trees",
    "WeightedEnsemble": "autogluon_weighted_ensemble",
}
FAMILIES = ("autogluon", "lightgbm", "torch", "ngboost")


@dataclass
class Alternative:
    name: str
    family: str
    params: dict
    status: str
    reason: str = ""
    wall_seconds: float | None = None
    cpu_seconds: float | None = None
    forecast: Callable | None = None
    package: str | None = None

    def predict(self, frame):
        if self.forecast is None:
            raise RuntimeError(f"{self.name} has no fitted predictor: {self.reason}")
        return safe_prediction(self.forecast(frame), len(frame))


def rows_of(x, rows):
    return x.loc[rows.vacancy.to_numpy()].reset_index(drop=True)


def category_levels(x):
    return {col: list(pd.unique(x[col].dropna()))
            for col in x if not pd.api.types.is_numeric_dtype(x[col])}


def categorical_frame(x, levels):
    return x.assign(**{col: pd.Categorical(x[col], categories=values) for col, values in levels.items()})


def collapse_scenarios(rows):
    labels = rows.assign(weighted_target=rows.weight * rows.target_value).groupby("vacancy", sort=False)
    collapsed = labels[["weighted_target", "weight"]].sum().reset_index()
    return collapsed.assign(target_value=collapsed.weighted_target / collapsed.weight)


def scale_of(train):
    return float(weighted_quantiles(train.target_value.to_numpy(), train.weight.to_numpy(), [.5])[0])


class PortfolioClock(AbstractCallback):
    """Measure fit and validation time from the actual AutoGluon callbacks."""

    def __init__(self):
        super().__init__()
        self.started = None
        self.durations = {}

    def _before_model_fit(self, trainer, model, time_limit=None, stack_name="core", level=1):
        self.started = (time.perf_counter(), time.process_time())
        return False, False

    def _after_model_fit(self, trainer, model_names, stack_name="core", level=1):
        if self.started is not None:
            wall, cpu = self.started
            duration = (time.perf_counter() - wall, time.process_time() - cpu)
            for name in model_names:
                self.durations[name] = duration
        self.started = None
        return False


@lru_cache(maxsize=12)
def load_auto(path):
    from autogluon.tabular import TabularPredictor

    return TabularPredictor.load(path, verbosity=0)


@dataclass
class AutoForecast:
    x: pd.DataFrame
    levels: dict
    package: str
    model: str
    scale: float

    def __call__(self, rows):
        features = categorical_frame(rows_of(self.x, rows), self.levels)
        predictions = load_auto(self.package).predict(features, model=self.model)
        return predictions.loc[:, list(QUANTILES)].to_numpy(dtype=float) * self.scale


def fit_auto(x, train, tune, path, threads, track, seed):
    from autogluon.features.generators import IdentityFeatureGenerator
    from autogluon.tabular import TabularPredictor

    training = collapse_scenarios(train)
    validation = collapse_scenarios(tune)
    train_x, val_x = rows_of(x, training), rows_of(x, validation)
    levels = category_levels(train_x)
    scale = scale_of(train)
    label = "__salary_target__"
    models = {key: dict(values) for key, values in AG_MODELS.items()}
    package = Path(path).resolve() / f"autogluon_{seed}"
    serial = 1
    while package.exists():
        package = Path(path).resolve() / f"autogluon_{seed}_{serial}"
        serial += 1
    clock = PortfolioClock()
    start, cpu = time.perf_counter(), time.process_time()
    predictor = TabularPredictor(label=label, problem_type="quantile", quantile_levels=list(QUANTILES),
                                eval_metric="pinball_loss", path=str(package), verbosity=0)
    predictor.fit(categorical_frame(train_x, levels).assign(**{label: training.target_value.to_numpy() / scale}),
                  tuning_data=categorical_frame(val_x, levels).assign(**{label: validation.target_value.to_numpy() / scale}),
                  presets="medium", hyperparameters=models, feature_generator=IdentityFeatureGenerator(),
                  num_cpus=threads, num_gpus=0, num_bag_folds=0, num_stack_levels=0, dynamic_stacking=False,
                  calibrate=False, fit_weighted_ensemble=True, callbacks=[clock])
    total = time.perf_counter() - start, time.process_time() - cpu
    leaderboard = predictor.leaderboard(silent=True).set_index("model")
    settings = {
        "track": track, "validation": "external_group_tuning_data", "bag_folds": 0, "stack_levels": 0,
        "hyperparameters": models,
        "scenario_training": "weighted mean per vacancy; AutoGluon quantile RF/XT ignore sample_weight",
        "train_vacancies": len(training), "tune_vacancies": len(validation),
        "portfolio_wall_seconds": total[0], "portfolio_cpu_seconds": total[1],
    }
    candidates = []
    for prefix, name in AUTO_MODELS.items():
        model = next((value for value in predictor.model_names() if value.startswith(prefix)), None)
        if model is None:
            candidates.append(Alternative(name, "AutoGluon", settings, "skipped",
                                          "Missing fitted model in AutoGluon portfolio", package=str(package)))
            continue
        params = dict(settings, model=model)
        seconds = clock.durations.get(model, (float(leaderboard.loc[model, "fit_time_marginal"]), None))
        params["timing_scope"] = "model fit and tuning-data evaluation" if model in clock.durations else "marginal wall fit"
        if prefix == "WeightedEnsemble":
            params["timing_scope"] = "full portfolio fit including weighted ensemble"
            params["ensemble_weights"] = {key: float(value) for key, value in
                                          predictor._trainer.load_model(model)._get_model_weights().items()}
            seconds = total
        forecast = AutoForecast(x, levels, str(package), model, scale)
        candidates.append(Alternative(name, "AutoGluon", params, "complete", wall_seconds=seconds[0],
                                      cpu_seconds=seconds[1], forecast=forecast, package=str(package)))
    return candidates


def fit_lightgbm(x, train, tune, threads, seed):
    from lightgbm import LGBMRegressor, early_stopping

    train_x, val_x = rows_of(x, train), rows_of(x, tune)
    levels = category_levels(train_x)
    train_x = categorical_frame(train_x, levels)
    val_x = categorical_frame(val_x, levels)
    scale = scale_of(train)
    configs = {"n_estimators": 420, "num_leaves": 15, "min_child_samples": 16, "learning_rate": .045,
               "reg_lambda": 2.0, "feature_fraction": .85, "n_jobs": threads, "random_state": seed,
               "force_col_wise": True, "verbosity": -1}
    models = []
    for quantile in QUANTILES:
        model = LGBMRegressor(objective="quantile", alpha=quantile, **configs)
        model.fit(train_x, train.target_value.to_numpy() / scale, sample_weight=train.weight.to_numpy(),
                  eval_set=[(val_x, tune.target_value.to_numpy() / scale)],
                  eval_sample_weight=[tune.weight.to_numpy()], callbacks=[early_stopping(35, verbose=False)])
        models.append(model)

    def forecast(rows):
        features = categorical_frame(rows_of(x, rows), levels)
        return np.column_stack([model.predict(features) for model in models]) * scale

    params = dict(configs, objective="quantile", quantiles=list(QUANTILES), validation="weighted_external_groups",
                  best_iterations=[model.best_iteration_ for model in models], scenario_weighting="sample_weight")
    return forecast, params


def neural_input(train_x):
    categorical = list(category_levels(train_x))
    numeric = [col for col in train_x if col not in categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                                      StandardScaler()), numeric))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                           dtype=np.float32, max_categories=32), categorical))
    return ColumnTransformer(transformers)


def log_rate_distribution(net, features):
    from torch.distributions import Normal
    from torch.nn.functional import softplus

    output = net(features)
    return Normal(output[:, 0], softplus(output[:, 1]).clamp(min=.03, max=4.0))


def torch_quantiles(net, features, scale):
    import torch

    with torch.inference_mode():
        distribution = log_rate_distribution(net, features)
        q = features.new_tensor(QUANTILES).reshape(-1, 1)
        return distribution.icdf(q).clamp(min=-20, max=20).exp().T.numpy() * scale


def fit_torch(x, train, tune, threads, seed):
    import torch
    from torch import nn

    train_x, val_x = rows_of(x, train), rows_of(x, tune)
    transformer = neural_input(train_x)
    x_train = torch.as_tensor(np.asarray(transformer.fit_transform(train_x), dtype=np.float32))
    x_val = torch.as_tensor(np.asarray(transformer.transform(val_x), dtype=np.float32))
    scale = scale_of(train)
    y = torch.as_tensor(np.log(train.target_value.to_numpy() / scale), dtype=torch.float32)
    weights = torch.as_tensor(train.weight.to_numpy(), dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x_train.shape[1], 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 2))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.003)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    best_loss, best_epoch, saved = np.inf, 0, None
    try:
        for epoch in range(1, 101):
            net.train()
            order = torch.randperm(len(x_train), generator=generator)
            for batch in order.split(192):
                distribution = log_rate_distribution(net, x_train[batch])
                objective = -(distribution.log_prob(y[batch]) * weights[batch]).sum() / weights[batch].sum()
                optimizer.zero_grad()
                objective.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 3)
                optimizer.step()
            net.eval()
            value = loss(tune, torch_quantiles(net, x_val, scale))
            if value < best_loss:
                best_loss, best_epoch = value, epoch
                saved = {key: tensor.detach().clone() for key, tensor in net.state_dict().items()}
            if epoch >= 20 and epoch - best_epoch >= 16:
                break
    finally:
        torch.set_num_threads(previous_threads)
    if saved is None:
        raise ValueError("Training failed to produce a finite tuning loss")
    net.load_state_dict(saved)
    net.eval()

    def forecast(rows):
        values = transformer.transform(rows_of(x, rows))
        features = torch.as_tensor(np.asarray(values, dtype=np.float32))
        return torch_quantiles(net, features, scale)

    params = {
        "distribution": "heteroscedastic LogNormal", "loss": "weighted Normal NLL on log(y/median)",
        "validation": "best epoch by weighted pinball on external groups", "epoch": best_epoch,
        "epochs_run": epoch, "validation_pinball": best_loss, "learning_rate": .0025,
        "layers": [64, 32], "quantiles": list(QUANTILES), "seed": seed, "scenario_weighting": "weighted NLL",
        "primary_source": "https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributions/normal.py",
    }
    return forecast, params


def fit_ngboost(x, train, tune, seed):
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    from ngboost.scores import LogScore

    train_x, val_x = rows_of(x, train), rows_of(x, tune)
    transformer = neural_input(train_x)
    scale = scale_of(train)
    model = NGBRegressor(Dist=Normal, Score=LogScore, n_estimators=300, learning_rate=.035,
                         random_state=seed, verbose=False, early_stopping_rounds=30)
    model.fit(transformer.fit_transform(train_x), np.log(train.target_value.to_numpy() / scale),
              X_val=transformer.transform(val_x), Y_val=np.log(tune.target_value.to_numpy() / scale),
              sample_weight=train.weight.to_numpy(), val_sample_weight=tune.weight.to_numpy())

    def forecast(rows):
        distribution = model.pred_dist(transformer.transform(rows_of(x, rows)))
        return np.column_stack([np.exp(distribution.ppf(alpha)) for alpha in QUANTILES]) * scale

    params = {"distribution": "LogNormal", "n_estimators": 300, "learning_rate": .035,
              "validation": "external_groups", "scenario_weighting": "sample_weight", "seed": seed}
    return forecast, params


def elapsed_candidate(name, family, track, tune, fit):
    start, cpu = time.perf_counter(), time.process_time()
    try:
        forecast, params = fit()
        candidate = Alternative(name, family, dict(params, track=track), "complete", forecast=forecast)
        candidate.predict(tune)
    except Exception as exc:
        candidate = Alternative(name, family, {"track": track}, "failed", f"{type(exc).__name__}: {exc}")
    candidate.wall_seconds = time.perf_counter() - start
    candidate.cpu_seconds = time.process_time() - cpu
    return candidate


def fit_alternatives(x, train, tune, path, threads=2, track="monthly", *, seed=261203, families=None):
    """Fit and evaluate using only training and externally assigned tuning groups."""
    if not x.index.is_unique or set(train.group) & set(tune.group) or set(train.vacancy) & set(tune.vacancy):
        raise ValueError("Feature indices must be unique and training and tuning groups disjoint")
    if isinstance(families, str):
        families = (families,)
    requested = set(FAMILIES if families is None else families)
    if requested.difference(FAMILIES):
        raise ValueError(f"Unknown alternative families: {sorted(requested.difference(FAMILIES))}")
    predictions = []
    if "autogluon" in requested:
        start, cpu = time.perf_counter(), time.process_time()
        try:
            candidates = fit_auto(x, train, tune, path, threads, track, seed)
            for candidate in candidates:
                if candidate.status == "complete":
                    candidate.predict(tune)
        except Exception as exc:
            candidates = [Alternative(name, "AutoGluon", {"track": track}, "failed", f"{type(exc).__name__}: {exc}",
                                      time.perf_counter() - start, time.process_time() - cpu)
                          for name in AUTO_MODELS.values()]
        predictions.extend(candidates)
    if "lightgbm" in requested:
        predictions.append(elapsed_candidate("lightgbm_quantile", "LightGBM", track, tune,
                                             lambda: fit_lightgbm(x, train, tune, threads, seed)))
    if "torch" in requested:
        predictions.append(elapsed_candidate("torch_lognormal", "PyTorch", track, tune,
                                             lambda: fit_torch(x, train, tune, threads, seed)))
    if "ngboost" in requested:
        if find_spec("ngboost") is None:
            predictions.append(Alternative("ngboost_lognormal", "NGBoost", {"track": track}, "skipped",
                                           "NGBoost is not installed; package download failed with TLS EOF"))
        else:
            predictions.append(elapsed_candidate("ngboost_lognormal", "NGBoost", track, tune,
                                                 lambda: fit_ngboost(x, train, tune, seed)))
    return predictions
