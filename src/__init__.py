"""
Market Prognosses - Crisis Prediction System Based on Lagrange Equation

This package provides tools for predicting stock market behavior in crisis states
using mathematical modeling through the Lagrange equation.

Main modules:
    - data_loader: Data loading and preprocessing
    - lagrange_model: Lagrange equation model implementation
    - calibration: Parameter calibration and optimization
    - crisis_detector: Crisis detection and evaluation
    - visualization: Plotting and visualization functions
"""

__version__ = "1.0.0"
__author__ = "Market Prognosses Team"

# Import main classes and functions for convenient access
from src.lagrange_model import LagrangeModel
from src.calibration import ModelCalibrator, calibrate_model
from src.crisis_detector import CrisisDetector
from src.data_loader import (
    load_market_data,
    compute_returns,
    compute_volatility,
    compute_aggregated_variable,
    identify_crisis_periods,
    split_train_test
)
from src.visualization import (
    plot_timeseries,
    plot_parameters_evolution,
    plot_phase_portrait,
    plot_stability_indicator,
    plot_crisis_probability,
    plot_confusion_matrix,
    plot_backtest_results,
    plot_crisis_analysis
)

__all__ = [
    # Core classes
    'LagrangeModel',
    'ModelCalibrator',
    'CrisisDetector',
    
    # Data functions
    'load_market_data',
    'compute_returns',
    'compute_volatility',
    'compute_aggregated_variable',
    'identify_crisis_periods',
    'split_train_test',
    
    # Calibration
    'calibrate_model',
    
    # Visualization
    'plot_timeseries',
    'plot_parameters_evolution',
    'plot_phase_portrait',
    'plot_stability_indicator',
    'plot_crisis_probability',
    'plot_confusion_matrix',
    'plot_backtest_results',
    'plot_crisis_analysis',
]
