"""AP-JEPA: anisotropic predictors for JEPA world models."""

from ap_jepa.metrics import full_readout_r2
from ap_jepa.metrics import mean_correlation_coefficient
from ap_jepa.metrics import single_coordinate_r2
from ap_jepa.posthoc import TemporalAlignment
from ap_jepa.predictors import anisotropic_prediction_loss
from ap_jepa.predictors import decompose_prediction_loss
from ap_jepa.predictors import dense_prediction_loss
from ap_jepa.predictors import fit_anisotropic_predictor
from ap_jepa.predictors import fit_dense_predictor
from ap_jepa.regularizers import PairSIGReg
from ap_jepa.regularizers import SIGReg

__all__ = [
    "PairSIGReg",
    "SIGReg",
    "TemporalAlignment",
    "anisotropic_prediction_loss",
    "decompose_prediction_loss",
    "dense_prediction_loss",
    "fit_anisotropic_predictor",
    "fit_dense_predictor",
    "full_readout_r2",
    "mean_correlation_coefficient",
    "single_coordinate_r2",
]
