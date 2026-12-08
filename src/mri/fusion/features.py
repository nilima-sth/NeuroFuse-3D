"""Serialized MRI and clinical feature transformation for frozen-model inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .preprocessing import DemographicPreprocessor, TemporalClinicalPreprocessor


OOF_PROBABILITY_COLUMNS = ("mri_probability_0", "mri_probability_1", "mri_probability_2")


@dataclass(frozen=True)
class FeatureTransform:
    name: str
    preprocessor: DemographicPreprocessor | TemporalClinicalPreprocessor | None

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        probabilities = frame.loc[:, OOF_PROBABILITY_COLUMNS].to_numpy(dtype=np.float32)
        if self.preprocessor is None:
            return probabilities
        return np.column_stack((probabilities, self.preprocessor.transform(frame))).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_group": self.name,
            "preprocessor": None if self.preprocessor is None else self.preprocessor.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureTransform":
        name = str(payload["feature_group"])
        serialized = payload.get("preprocessor")
        if name == "mri_only":
            if serialized is not None:
                raise ValueError("MRI-only transform must not contain a clinical preprocessor.")
            return cls(name, None)
        if name == "mri_plus_demographics":
            return cls(name, DemographicPreprocessor.from_dict(serialized))
        if name in {
            "mri_plus_demographics_timestamped_cognitive_no_mmse",
            "mri_plus_demographics_timestamped_cognitive_with_mmse",
        }:
            return cls(name, TemporalClinicalPreprocessor.from_dict(serialized))
        raise ValueError(f"Unsupported serialized late-fusion feature group: {name}")
