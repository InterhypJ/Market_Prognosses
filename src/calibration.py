"""
Model calibration module for Market Prognosses.

This module provides tools for calibrating the Lagrange model parameters
(P, Q, n) from observed market data using optimization techniques.
"""

from typing import Dict, Tuple, Optional, List
import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
import warnings

from src.lagrange_model import LagrangeModel


class ModelCalibrator:
    """
    Calibrator for Lagrange model parameters.
    
    Calibrates parameters P, Q, n by minimizing the difference between
    observed and model-predicted derivatives:
        min Σ(dy/dt_observed - dy/dt_model)²
    
    Example:
        >>> calibrator = ModelCalibrator()
        >>> y_data = pd.Series([0.1, 0.15, 0.2, 0.18, 0.16])
        >>> params, metrics = calibrator.calibrate(y_data)
        >>> print(f"P={params['P']:.4f}, Q={params['Q']:.4f}, n={params['n']:.4f}")
    """
    
    def __init__(self):
        """Initialize calibrator."""
        self.best_params = None
        self.calibration_history = []
    
    def calibrate(
        self,
        y_data: pd.Series,
        method: str = "differential_evolution",
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        initial_guess: Optional[Dict[str, float]] = None
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Calibrate model parameters from data.
        
        Args:
            y_data: Time series of aggregated variable
            method: Optimization method
                - 'differential_evolution': Global optimization (recommended)
                - 'L-BFGS-B': Local optimization with bounds
                - 'Nelder-Mead': Simplex optimization
            bounds: Parameter bounds dict {'P': (min, max), 'Q': (min, max), 'n': (min, max)}
            initial_guess: Initial parameter values (for local methods)
            
        Returns:
            Tuple of (parameters dict, metrics dict)
            - parameters: {'P': value, 'Q': value, 'n': value}
            - metrics: {'loss': value, 'r_squared': value}
            
        Example:
            >>> calibrator = ModelCalibrator()
            >>> params, metrics = calibrator.calibrate(y_data, method='differential_evolution')
        """
        # Clean data
        y_data = y_data.dropna()
        if len(y_data) < 10:
            raise ValueError("Insufficient data for calibration (need at least 10 points)")
        
        # Compute observed derivative
        dydt_observed = self._compute_derivative(y_data)
        
        # Align data
        valid_indices = dydt_observed.dropna().index
        y_values = y_data.loc[valid_indices].values
        dydt_values = dydt_observed.loc[valid_indices].values
        
        if len(y_values) < 5:
            raise ValueError("Insufficient valid data points after derivative computation")
        
        # Set default bounds
        if bounds is None:
            bounds = {
                'P': (0.001, 10.0),
                'Q': (0.0001, 1.0),
                'n': (1.1, 5.0)
            }
        
        # Define objective function
        def objective(params):
            P, Q, n = params
            if P <= 0 or Q <= 0 or n <= 1:
                return 1e10  # Invalid parameters
            
            try:
                model = LagrangeModel(P=P, Q=Q, n=n)
                dydt_model = model.derivative_array(y_values)
                
                # Mean squared error
                mse = np.mean((dydt_values - dydt_model) ** 2)
                return mse
                
            except Exception:
                return 1e10
        
        # Optimize
        try:
            if method == "differential_evolution":
                # Global optimization
                bounds_list = [bounds['P'], bounds['Q'], bounds['n']]
                result = differential_evolution(
                    objective,
                    bounds=bounds_list,
                    maxiter=1000,
                    seed=42,
                    atol=1e-6,
                    tol=1e-6,
                    workers=1
                )
                
            elif method in ["L-BFGS-B", "Nelder-Mead"]:
                # Local optimization
                if initial_guess is None:
                    # Use middle of bounds as initial guess
                    x0 = [
                        (bounds['P'][0] + bounds['P'][1]) / 2,
                        (bounds['Q'][0] + bounds['Q'][1]) / 2,
                        (bounds['n'][0] + bounds['n'][1]) / 2
                    ]
                else:
                    x0 = [initial_guess['P'], initial_guess['Q'], initial_guess['n']]
                
                if method == "L-BFGS-B":
                    bounds_list = [bounds['P'], bounds['Q'], bounds['n']]
                    result = minimize(
                        objective,
                        x0=x0,
                        method='L-BFGS-B',
                        bounds=bounds_list
                    )
                else:  # Nelder-Mead
                    result = minimize(
                        objective,
                        x0=x0,
                        method='Nelder-Mead'
                    )
            else:
                raise ValueError(f"Unknown optimization method: {method}")
            
            if not result.success:
                warnings.warn(f"Optimization did not converge: {result.message}")
            
            # Extract parameters
            P_opt, Q_opt, n_opt = result.x
            
            # Compute metrics
            model = LagrangeModel(P=P_opt, Q=Q_opt, n=n_opt)
            dydt_model = model.derivative_array(y_values)
            
            loss = result.fun
            r_squared = self._compute_r_squared(dydt_values, dydt_model)
            
            params = {'P': P_opt, 'Q': Q_opt, 'n': n_opt}
            metrics = {'loss': loss, 'r_squared': r_squared}
            
            self.best_params = params
            self.calibration_history.append({
                'params': params,
                'metrics': metrics,
                'method': method
            })
            
            return params, metrics
            
        except Exception as e:
            raise RuntimeError(f"Calibration failed: {str(e)}")
    
    def rolling_calibration(
        self,
        y_data: pd.Series,
        window: int = 252,
        step: int = 21,
        method: str = "L-BFGS-B"
    ) -> pd.DataFrame:
        """
        Perform rolling window calibration.
        
        Args:
            y_data: Time series of aggregated variable
            window: Rolling window size
            step: Step size between windows
            method: Optimization method
            
        Returns:
            DataFrame with columns: P, Q, n, loss, r_squared
            Index is the end date of each window
            
        Example:
            >>> calibrator = ModelCalibrator()
            >>> rolling_params = calibrator.rolling_calibration(y_data, window=252, step=21)
            >>> print(rolling_params.head())
        """
        y_data = y_data.dropna()
        
        if len(y_data) < window:
            raise ValueError(f"Data length ({len(y_data)}) < window size ({window})")
        
        results = []
        dates = []
        
        # Use previous parameters as initial guess for next window
        prev_params = None
        
        for i in range(window, len(y_data), step):
            window_data = y_data.iloc[i-window:i]
            
            try:
                params, metrics = self.calibrate(
                    window_data,
                    method=method,
                    initial_guess=prev_params
                )
                
                results.append({
                    'P': params['P'],
                    'Q': params['Q'],
                    'n': params['n'],
                    'loss': metrics['loss'],
                    'r_squared': metrics['r_squared']
                })
                dates.append(window_data.index[-1])
                
                prev_params = params
                
            except Exception as e:
                warnings.warn(f"Calibration failed for window ending {window_data.index[-1]}: {str(e)}")
                continue
        
        if not results:
            raise RuntimeError("All rolling calibrations failed")
        
        df = pd.DataFrame(results, index=dates)
        return df
    
    def _compute_derivative(self, y_data: pd.Series) -> pd.Series:
        """
        Compute numerical derivative using finite differences.
        
        Uses central differences: dy/dt ≈ (y[i+1] - y[i-1]) / (2*dt)
        
        Args:
            y_data: Time series data
            
        Returns:
            Series of derivatives
        """
        # Get time differences (in days if datetime index)
        if isinstance(y_data.index, pd.DatetimeIndex):
            dt = (y_data.index[1] - y_data.index[0]).days
        else:
            dt = 1.0
        
        # Central differences
        dydt = pd.Series(index=y_data.index, dtype=float)
        
        # Interior points
        for i in range(1, len(y_data) - 1):
            dydt.iloc[i] = (y_data.iloc[i + 1] - y_data.iloc[i - 1]) / (2 * dt)
        
        # Forward difference for first point
        if len(y_data) > 1:
            dydt.iloc[0] = (y_data.iloc[1] - y_data.iloc[0]) / dt
        
        # Backward difference for last point
        if len(y_data) > 1:
            dydt.iloc[-1] = (y_data.iloc[-1] - y_data.iloc[-2]) / dt
        
        return dydt
    
    def _compute_r_squared(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """
        Compute coefficient of determination R².
        
        R² = 1 - SS_res / SS_tot
        where SS_res = Σ(y_true - y_pred)²
              SS_tot = Σ(y_true - mean(y_true))²
        
        Args:
            y_true: Observed values
            y_pred: Predicted values
            
        Returns:
            R² value (1 = perfect fit, 0 = no better than mean)
        """
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot < 1e-10:
            return 0.0
        
        r_squared = 1 - (ss_res / ss_tot)
        return r_squared
    
    def get_best_parameters(self) -> Optional[Dict[str, float]]:
        """
        Get the best calibrated parameters.
        
        Returns:
            Dictionary with 'P', 'Q', 'n' or None if not calibrated yet
        """
        return self.best_params


def calibrate_model(
    y_data: pd.Series,
    method: str = "differential_evolution",
    **kwargs
) -> Tuple[LagrangeModel, Dict[str, float]]:
    """
    Convenience function to calibrate model and return LagrangeModel instance.
    
    Args:
        y_data: Time series of aggregated variable
        method: Optimization method
        **kwargs: Additional arguments for ModelCalibrator.calibrate()
        
    Returns:
        Tuple of (LagrangeModel instance, metrics dict)
        
    Example:
        >>> model, metrics = calibrate_model(y_data)
        >>> print(f"R²: {metrics['r_squared']:.4f}")
    """
    calibrator = ModelCalibrator()
    params, metrics = calibrator.calibrate(y_data, method=method, **kwargs)
    
    model = LagrangeModel(P=params['P'], Q=params['Q'], n=params['n'])
    
    return model, metrics
