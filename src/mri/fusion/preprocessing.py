"""Train-only preprocessing for leakage-safe demographic fusion inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .clinical import BASELINE_FEATURES, COGNITIVE_FEATURES


CONTINUOUS_FEATURES = ("age_at_visit", "education_years")
CATEGORICAL_FEATURES = (
    "sex", "apoe", "father_dementia_history", "mother_dementia_history",
)
MISSING_TOKEN = "__MISSING__"
UNKNOWN_TOKEN = "__UNKNOWN__"


def _category_token(value: Any) -> str:
    if pd.isna(value):
        return MISSING_TOKEN
    numeric = float(value)
    if not np.isfinite(numeric):
        return MISSING_TOKEN
    return format(numeric, ".12g")


def _category_sort_key(token: str) -> tuple[int, float | str]:
    if token in {MISSING_TOKEN, UNKNOWN_TOKEN}:
        return (1, token)
    return (0, float(token))


@dataclass(frozen=True)
class DemographicPreprocessor:
    """Serializable train-fitted scaler, imputer, and categorical encoder."""

    medians: dict[str, float]
    means: dict[str, float]
    scales: dict[str, float]
    categories: dict[str, tuple[str, ...]]
    fitted_rows: int

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "DemographicPreprocessor":
        missing = set(BASELINE_FEATURES).difference(frame.columns)
        if missing:
            raise ValueError(f"Clinical frame is missing baseline features: {', '.join(sorted(missing))}")
        if "split" in frame and not frame["split"].eq("train").all():
            raise ValueError("Demographic preprocessing may be fitted on training rows only.")
        if frame.empty:
            raise ValueError("Demographic preprocessing requires non-empty training rows.")

        medians: dict[str, float] = {}
        means: dict[str, float] = {}
        scales: dict[str, float] = {}
        for feature in CONTINUOUS_FEATURES:
            values = pd.to_numeric(frame[feature], errors="coerce")
            if values.notna().sum() == 0:
                raise ValueError(f"Continuous feature {feature} has no observed training values.")
            median = float(values.median())
            imputed = values.fillna(median).to_numpy(dtype=np.float64)
            mean = float(imputed.mean())
            scale = float(imputed.std(ddof=0))
            medians[feature] = median
            means[feature] = mean
            scales[feature] = scale if scale > 0 else 1.0

        categories: dict[str, tuple[str, ...]] = {}
        for feature in CATEGORICAL_FEATURES:
            observed = {_category_token(value) for value in frame[feature]}
            observed.update({MISSING_TOKEN, UNKNOWN_TOKEN})
            categories[feature] = tuple(sorted(observed, key=_category_sort_key))
        return cls(
            medians=medians,
            means=means,
            scales=scales,
            categories=categories,
            fitted_rows=int(len(frame)),
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for feature in CONTINUOUS_FEATURES:
            names.extend((feature, f"{feature}__missing"))
        for feature in CATEGORICAL_FEATURES:
            names.extend(f"{feature}=={category}" for category in self.categories[feature])
        return tuple(names)

    @property
    def output_dim(self) -> int:
        return len(self.feature_names)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        missing = set(BASELINE_FEATURES).difference(frame.columns)
        if missing:
            raise ValueError(f"Clinical frame is missing baseline features: {', '.join(sorted(missing))}")
        columns: list[np.ndarray] = []
        for feature in CONTINUOUS_FEATURES:
            values = pd.to_numeric(frame[feature], errors="coerce")
            missing_mask = values.isna().to_numpy(dtype=np.float32)
            imputed = values.fillna(self.medians[feature]).to_numpy(dtype=np.float64)
            standardized = ((imputed - self.means[feature]) / self.scales[feature]).astype(np.float32)
            columns.extend((standardized, missing_mask))
        for feature in CATEGORICAL_FEATURES:
            vocabulary = self.categories[feature]
            index = {category: position for position, category in enumerate(vocabulary)}
            encoded = np.zeros((len(frame), len(vocabulary)), dtype=np.float32)
            for row, value in enumerate(frame[feature]):
                token = _category_token(value)
                encoded[row, index.get(token, index[UNKNOWN_TOKEN])] = 1.0
            columns.extend(encoded[:, position] for position in range(encoded.shape[1]))
        if not columns:
            raise RuntimeError("Demographic preprocessing produced no columns.")
        matrix = np.column_stack(columns).astype(np.float32, copy=False)
        if matrix.shape != (len(frame), self.output_dim) or not np.isfinite(matrix).all():
            raise RuntimeError("Demographic preprocessing produced an invalid matrix.")
        return matrix

    def to_dict(self) -> dict[str, Any]:
        return {
            "continuous_features": list(CONTINUOUS_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "medians": self.medians,
            "means": self.means,
            "scales": self.scales,
            "categories": {key: list(value) for key, value in self.categories.items()},
            "fitted_rows": self.fitted_rows,
            "feature_names": list(self.feature_names),
            "output_dim": self.output_dim,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DemographicPreprocessor":
        if tuple(payload["continuous_features"]) != CONTINUOUS_FEATURES:
            raise ValueError("Continuous feature contract is incompatible.")
        if tuple(payload["categorical_features"]) != CATEGORICAL_FEATURES:
            raise ValueError("Categorical feature contract is incompatible.")
        instance = cls(
            medians={key: float(value) for key, value in payload["medians"].items()},
            means={key: float(value) for key, value in payload["means"].items()},
            scales={key: float(value) for key, value in payload["scales"].items()},
            categories={key: tuple(value) for key, value in payload["categories"].items()},
            fitted_rows=int(payload["fitted_rows"]),
        )
        if list(instance.feature_names) != payload["feature_names"] or instance.output_dim != payload["output_dim"]:
            raise ValueError("Serialized demographic feature layout is incompatible.")
        return instance


@dataclass(frozen=True)
class DemographicMMSEPreprocessor:
    """Train-fitted demographic encoding with an explicit MMSE ablation input."""

    demographics: DemographicPreprocessor
    mmse_median: float
    mmse_mean: float
    mmse_scale: float

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "DemographicMMSEPreprocessor":
        if "mmse" not in frame:
            raise ValueError("MMSE ablation requires an mmse column.")
        if "split" in frame and not frame["split"].eq("train").all():
            raise ValueError("MMSE preprocessing may be fitted on training rows only.")
        demographics = DemographicPreprocessor.fit(frame)
        values = pd.to_numeric(frame["mmse"], errors="coerce")
        if values.notna().sum() == 0:
            raise ValueError("MMSE has no observed training values.")
        median = float(values.median())
        imputed = values.fillna(median).to_numpy(dtype=np.float64)
        mean = float(imputed.mean())
        scale = float(imputed.std(ddof=0))
        return cls(demographics, median, mean, scale if scale > 0 else 1.0)

    @property
    def fitted_rows(self) -> int:
        return self.demographics.fitted_rows

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.demographics.feature_names + ("mmse", "mmse__missing")

    @property
    def output_dim(self) -> int:
        return len(self.feature_names)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        demographics = self.demographics.transform(frame)
        values = pd.to_numeric(frame["mmse"], errors="coerce")
        missing = values.isna().to_numpy(dtype=np.float32)
        standardized = (
            (values.fillna(self.mmse_median).to_numpy(dtype=np.float64) - self.mmse_mean)
            / self.mmse_scale
        ).astype(np.float32)
        matrix = np.column_stack((demographics, standardized, missing)).astype(np.float32, copy=False)
        if matrix.shape != (len(frame), self.output_dim) or not np.isfinite(matrix).all():
            raise RuntimeError("Demographic plus MMSE preprocessing produced an invalid matrix.")
        return matrix

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_group": "demographics_plus_mmse",
            "demographics": self.demographics.to_dict(),
            "mmse_median": self.mmse_median,
            "mmse_mean": self.mmse_mean,
            "mmse_scale": self.mmse_scale,
            "feature_names": list(self.feature_names),
            "output_dim": self.output_dim,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DemographicMMSEPreprocessor":
        if payload.get("feature_group") != "demographics_plus_mmse":
            raise ValueError("Serialized MMSE feature-group contract is incompatible.")
        instance = cls(
            demographics=DemographicPreprocessor.from_dict(payload["demographics"]),
            mmse_median=float(payload["mmse_median"]),
            mmse_mean=float(payload["mmse_mean"]),
            mmse_scale=float(payload["mmse_scale"]),
        )
        if list(instance.feature_names) != payload["feature_names"] or instance.output_dim != payload["output_dim"]:
            raise ValueError("Serialized MMSE feature layout is incompatible.")
        return instance


@dataclass(frozen=True)
class TemporalClinicalPreprocessor:
    """Train-fitted demographics plus explicitly selected temporal measurements."""

    demographics: DemographicPreprocessor
    continuous_features: tuple[str, ...]
    medians: dict[str, float]
    means: dict[str, float]
    scales: dict[str, float]

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        *,
        continuous_features: tuple[str, ...],
    ) -> "TemporalClinicalPreprocessor":
        allowed = set(COGNITIVE_FEATURES)
        if not continuous_features or not set(continuous_features).issubset(allowed):
            raise ValueError("Temporal clinical features must be an explicit non-empty cognitive subset.")
        if len(continuous_features) != len(set(continuous_features)):
            raise ValueError("Temporal clinical feature selection contains duplicates.")
        missing = set(continuous_features).difference(frame.columns)
        if missing:
            raise ValueError(f"Clinical frame is missing temporal features: {', '.join(sorted(missing))}")
        if "split" in frame and not frame["split"].eq("train").all():
            raise ValueError("Temporal clinical preprocessing may be fitted on training rows only.")
        demographics = DemographicPreprocessor.fit(frame)
        medians: dict[str, float] = {}
        means: dict[str, float] = {}
        scales: dict[str, float] = {}
        for feature in continuous_features:
            values = pd.to_numeric(frame[feature], errors="coerce")
            if values.notna().sum() == 0:
                # An all-missing fold remains representable through its missingness
                # indicator without borrowing a statistic from held subjects.
                median = mean = 0.0
                scale = 1.0
            else:
                median = float(values.median())
                imputed = values.fillna(median).to_numpy(dtype=np.float64)
                mean = float(imputed.mean())
                raw_scale = float(imputed.std(ddof=0))
                scale = raw_scale if raw_scale > 0 else 1.0
            medians[feature] = median
            means[feature] = mean
            scales[feature] = scale
        return cls(demographics, continuous_features, medians, means, scales)

    @property
    def fitted_rows(self) -> int:
        return self.demographics.fitted_rows

    @property
    def feature_names(self) -> tuple[str, ...]:
        names = list(self.demographics.feature_names)
        for feature in self.continuous_features:
            names.extend((feature, f"{feature}__missing"))
        return tuple(names)

    @property
    def output_dim(self) -> int:
        return len(self.feature_names)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.demographics.transform(frame)
        columns: list[np.ndarray] = [matrix[:, index] for index in range(matrix.shape[1])]
        for feature in self.continuous_features:
            values = pd.to_numeric(frame[feature], errors="coerce")
            missing = values.isna().to_numpy(dtype=np.float32)
            standardized = (
                (values.fillna(self.medians[feature]).to_numpy(dtype=np.float64) - self.means[feature])
                / self.scales[feature]
            ).astype(np.float32)
            columns.extend((standardized, missing))
        output = np.column_stack(columns).astype(np.float32, copy=False)
        if output.shape != (len(frame), self.output_dim) or not np.isfinite(output).all():
            raise RuntimeError("Temporal clinical preprocessing produced an invalid matrix.")
        return output

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_group": "demographics_plus_temporal_clinical",
            "demographics": self.demographics.to_dict(),
            "continuous_features": list(self.continuous_features),
            "medians": self.medians,
            "means": self.means,
            "scales": self.scales,
            "feature_names": list(self.feature_names),
            "output_dim": self.output_dim,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TemporalClinicalPreprocessor":
        if payload.get("feature_group") != "demographics_plus_temporal_clinical":
            raise ValueError("Serialized temporal clinical feature-group contract is incompatible.")
        instance = cls(
            demographics=DemographicPreprocessor.from_dict(payload["demographics"]),
            continuous_features=tuple(payload["continuous_features"]),
            medians={key: float(value) for key, value in payload["medians"].items()},
            means={key: float(value) for key, value in payload["means"].items()},
            scales={key: float(value) for key, value in payload["scales"].items()},
        )
        if list(instance.feature_names) != payload["feature_names"] or instance.output_dim != payload["output_dim"]:
            raise ValueError("Serialized temporal clinical feature layout is incompatible.")
        return instance
