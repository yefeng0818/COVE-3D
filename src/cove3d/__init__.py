"""COVE-3D: Probabilistic reconstruction of three-dimensional ocean currents from SWOT altimetry."""
from __future__ import annotations

from cove3d.esqg import ESQGResult, esqg_inversion
from cove3d.features import FEATURE_NAMES, compute_ssh_features, normalize_features
from cove3d.losses import MultiScale3DProbabilisticLoss
from cove3d.model import COVE3D, load_cove3d, predict_ensemble
from cove3d.utils import load_config

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "COVE3D",
    "ESQGResult",
    "FEATURE_NAMES",
    "MultiScale3DProbabilisticLoss",
    "compute_ssh_features",
    "esqg_inversion",
    "load_config",
    "load_cove3d",
    "normalize_features",
    "predict_ensemble",
]
