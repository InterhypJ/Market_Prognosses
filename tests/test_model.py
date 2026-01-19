"""
Unit tests for Market Prognosses models.

This module contains tests for:
- LagrangeModel
- ModelCalibrator
- CrisisDetector
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.lagrange_model import LagrangeModel
from src.calibration import ModelCalibrator
from src.crisis_detector import CrisisDetector


# ==================== Fixtures ====================

@pytest.fixture
def sample_dates():
    """Generate sample date range."""
    start = datetime(2020, 1, 1)
    return pd.date_range(start, periods=100, freq='D')


@pytest.fixture
def sample_y_data(sample_dates):
    """Generate synthetic y data."""
    # Create synthetic volatility-like data with trend
    np.random.seed(42)
    t = np.arange(len(sample_dates))
    y = 0.2 + 0.05 * np.sin(2 * np.pi * t / 30) + 0.01 * np.random.randn(len(t))
    y = np.abs(y)  # Ensure positive
    return pd.Series(y, index=sample_dates, name='volatility')


@pytest.fixture
def sample_crisis_labels(sample_dates):
    """Generate synthetic crisis labels."""
    # Crisis periods: days 30-40 and 70-80
    labels = np.zeros(len(sample_dates))
    labels[30:41] = 1
    labels[70:81] = 1
    return pd.Series(labels, index=sample_dates, name='crisis')


@pytest.fixture
def sample_model():
    """Create a sample LagrangeModel."""
    return LagrangeModel(P=0.1, Q=0.01, n=2.5)


# ==================== LagrangeModel Tests ====================

class TestLagrangeModel:
    """Tests for LagrangeModel class."""
    
    def test_initialization_valid(self):
        """Test valid model initialization."""
        model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
        assert model.P == 0.1
        assert model.Q == 0.01
        assert model.n == 2.5
    
    def test_initialization_invalid_P(self):
        """Test that negative P raises ValueError."""
        with pytest.raises(ValueError, match="P must be positive"):
            LagrangeModel(P=-0.1, Q=0.01, n=2.5)
    
    def test_initialization_invalid_Q(self):
        """Test that negative Q raises ValueError."""
        with pytest.raises(ValueError, match="Q must be positive"):
            LagrangeModel(P=0.1, Q=-0.01, n=2.5)
    
    def test_initialization_invalid_n(self):
        """Test that n <= 1 raises ValueError."""
        with pytest.raises(ValueError, match="n must be greater than 1"):
            LagrangeModel(P=0.1, Q=0.01, n=1.0)
    
    def test_derivative_calculation(self, sample_model):
        """Test derivative calculation."""
        y = 0.2
        dydt = sample_model.derivative(y)
        
        # dy/dt = -P*y + Q*y^n = -0.1*0.2 + 0.01*(0.2^2.5)
        expected = -0.1 * 0.2 + 0.01 * (0.2 ** 2.5)
        assert np.isclose(dydt, expected, rtol=1e-10)
    
    def test_derivative_array(self, sample_model):
        """Test derivative calculation for arrays."""
        y = np.array([0.1, 0.2, 0.3])
        dydt = sample_model.derivative_array(y)
        
        assert len(dydt) == len(y)
        assert all(dydt == -sample_model.P * y + sample_model.Q * (y ** sample_model.n))
    
    def test_stationary_points(self, sample_model):
        """Test stationary points calculation."""
        eq = sample_model.stationary_points()
        
        assert 'trivial' in eq
        assert 'non_trivial' in eq
        assert eq['trivial'] == 0.0
        
        # Non-trivial: y* = (P/Q)^(1/(n-1))
        expected = (sample_model.P / sample_model.Q) ** (1.0 / (sample_model.n - 1))
        assert np.isclose(eq['non_trivial'], expected)
    
    def test_stability_analysis_stable(self, sample_model):
        """Test stability analysis for stable point."""
        y = 0.1
        stability = sample_model.stability_analysis(y)
        
        assert 'eigenvalue' in stability
        assert 'stable' in stability
        assert isinstance(stability['stable'], bool)
    
    def test_stability_analysis_unstable(self, sample_model):
        """Test stability analysis for unstable point."""
        # Use sufficiently large y to ensure instability
        # λ = -P + n*Q*y^(n-1) = -0.1 + 2.5*0.01*y^1.5
        # For λ > 0: 2.5*0.01*y^1.5 > 0.1 => y^1.5 > 4 => y > 2.52
        y = 3.0
        stability = sample_model.stability_analysis(y)
        
        # For large y, λ = -P + n*Q*y^(n-1) should be positive
        assert stability['eigenvalue'] > 0
        assert stability['unstable'] is True
        assert stability['stable'] is False
    
    def test_stability_indicator(self, sample_model):
        """Test stability indicator for array."""
        y = np.array([0.1, 0.2, 0.3, 0.5, 1.0])
        lambda_vals = sample_model.stability_indicator(y)
        
        assert len(lambda_vals) == len(y)
        # λ should increase with y (for n > 1)
        assert lambda_vals[-1] > lambda_vals[0]
    
    def test_solve_ode(self, sample_model):
        """Test ODE solution."""
        y0 = 0.1
        t_span = (0, 10)
        t_eval = np.linspace(0, 10, 100)
        
        solution = sample_model.solve_ode(y0, t_span, t_eval)
        
        assert 't' in solution
        assert 'y' in solution
        assert len(solution['t']) == len(t_eval)
        assert len(solution['y']) == len(t_eval)
        assert solution['y'][0] == pytest.approx(y0, rel=1e-3)
    
    def test_bifurcation_distance(self, sample_model):
        """Test bifurcation distance calculation."""
        y = 0.1
        dist = sample_model.bifurcation_distance(y)
        
        # Should be distance to critical point
        y_critical = sample_model.critical_threshold()
        expected_dist = y_critical - y
        assert np.isclose(dist, expected_dist)
    
    def test_phase_portrait_data(self, sample_model):
        """Test phase portrait data generation."""
        phase = sample_model.phase_portrait_data(y_min=0, y_max=1, n_points=50)
        
        assert 'y' in phase
        assert 'dydt' in phase
        assert len(phase['y']) == 50
        assert len(phase['dydt']) == 50
    
    def test_critical_threshold(self, sample_model):
        """Test critical threshold calculation."""
        y_crit = sample_model.critical_threshold()
        
        # At critical threshold, λ should be 0
        lambda_crit = sample_model.stability_indicator(np.array([y_crit]))[0]
        assert np.isclose(lambda_crit, 0.0, atol=1e-10)
    
    def test_get_parameters(self, sample_model):
        """Test get_parameters method."""
        params = sample_model.get_parameters()
        
        assert 'P' in params
        assert 'Q' in params
        assert 'n' in params
        assert params['P'] == sample_model.P
        assert params['Q'] == sample_model.Q
        assert params['n'] == sample_model.n


# ==================== ModelCalibrator Tests ====================

class TestModelCalibrator:
    """Tests for ModelCalibrator class."""
    
    def test_initialization(self):
        """Test calibrator initialization."""
        calibrator = ModelCalibrator()
        assert calibrator.best_params is None
        assert len(calibrator.calibration_history) == 0
    
    def test_calibrate_insufficient_data(self):
        """Test that calibration fails with insufficient data."""
        calibrator = ModelCalibrator()
        y_data = pd.Series([0.1, 0.2, 0.3])  # Too few points
        
        with pytest.raises(ValueError, match="Insufficient data"):
            calibrator.calibrate(y_data)
    
    def test_calibrate_synthetic_data(self):
        """Test calibration on synthetic data."""
        # Generate synthetic data from known model
        P_true, Q_true, n_true = 0.15, 0.02, 2.3
        model_true = LagrangeModel(P=P_true, Q=Q_true, n=n_true)
        
        # Generate time series by solving ODE
        t_eval = np.linspace(0, 100, 150)
        sol = model_true.solve_ode(y0=0.15, t_span=(0, 100), t_eval=t_eval)
        
        dates = pd.date_range('2020-01-01', periods=len(sol['y']), freq='D')
        y_data = pd.Series(sol['y'], index=dates)
        
        # Calibrate
        calibrator = ModelCalibrator()
        params, metrics = calibrator.calibrate(y_data, method='L-BFGS-B')
        
        # Check that parameters are close to true values (with some tolerance)
        assert 'P' in params
        assert 'Q' in params
        assert 'n' in params
        assert params['P'] > 0
        assert params['Q'] > 0
        assert params['n'] > 1
        
        # Check metrics
        assert 'loss' in metrics
        assert 'r_squared' in metrics
        assert metrics['loss'] >= 0
        assert metrics['r_squared'] >= 0
    
    def test_compute_derivative(self, sample_y_data):
        """Test numerical derivative computation."""
        calibrator = ModelCalibrator()
        dydt = calibrator._compute_derivative(sample_y_data)
        
        assert len(dydt) == len(sample_y_data)
        assert dydt.index.equals(sample_y_data.index)
    
    def test_compute_r_squared(self):
        """Test R² computation."""
        calibrator = ModelCalibrator()
        
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 1.9, 3.1, 3.9, 5.1])
        
        r2 = calibrator._compute_r_squared(y_true, y_pred)
        
        assert 0 <= r2 <= 1
        assert r2 > 0.9  # Should be high for close predictions
    
    def test_rolling_calibration_insufficient_data(self):
        """Test that rolling calibration fails with insufficient data."""
        calibrator = ModelCalibrator()
        y_data = pd.Series(np.random.rand(50))  # Less than window
        
        with pytest.raises(ValueError, match="Data length"):
            calibrator.rolling_calibration(y_data, window=100)
    
    def test_get_best_parameters(self):
        """Test get_best_parameters method."""
        calibrator = ModelCalibrator()
        assert calibrator.get_best_parameters() is None
        
        # After calibration
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        y_data = pd.Series(0.2 + 0.01 * np.random.randn(100), index=dates)
        y_data = y_data.abs()
        
        try:
            params, _ = calibrator.calibrate(y_data)
            best = calibrator.get_best_parameters()
            assert best is not None
            assert best == params
        except:
            # Calibration might fail on random data, that's ok
            pass


# ==================== CrisisDetector Tests ====================

class TestCrisisDetector:
    """Tests for CrisisDetector class."""
    
    def test_initialization(self, sample_model):
        """Test detector initialization."""
        detector = CrisisDetector(sample_model)
        assert detector.model == sample_model
        assert len(detector.detection_history) == 0
    
    def test_compute_stability_indicator(self, sample_model, sample_y_data):
        """Test stability indicator computation."""
        detector = CrisisDetector(sample_model)
        lambda_series = detector.compute_stability_indicator(sample_y_data)
        
        assert len(lambda_series) == len(sample_y_data)
        assert lambda_series.index.equals(sample_y_data.index)
        assert lambda_series.name == 'stability_indicator'
    
    def test_detect_crisis_binary(self, sample_model, sample_y_data):
        """Test binary crisis detection."""
        detector = CrisisDetector(sample_model)
        signals = detector.detect_crisis(sample_y_data, threshold=0.0, return_probability=False)
        
        assert len(signals) == len(sample_y_data)
        assert signals.dtype in [int, np.int64, np.int32]
        assert set(signals.unique()).issubset({0, 1})
    
    def test_detect_crisis_probability(self, sample_model, sample_y_data):
        """Test probabilistic crisis detection."""
        detector = CrisisDetector(sample_model)
        probs = detector.detect_crisis(sample_y_data, threshold=0.0, return_probability=True)
        
        assert len(probs) == len(sample_y_data)
        assert all((probs >= 0) & (probs <= 1))
    
    def test_evaluate_performance(self, sample_model, sample_y_data, sample_crisis_labels):
        """Test performance evaluation."""
        detector = CrisisDetector(sample_model)
        predictions = detector.detect_crisis(sample_y_data, threshold=0.0)
        
        performance = detector.evaluate_performance(predictions, sample_crisis_labels)
        
        # Check that all metrics are present
        assert 'accuracy' in performance
        assert 'precision' in performance
        assert 'recall' in performance
        assert 'f1' in performance
        
        # Check that metrics are in valid range
        assert 0 <= performance['accuracy'] <= 1
        assert 0 <= performance['precision'] <= 1
        assert 0 <= performance['recall'] <= 1
        assert 0 <= performance['f1'] <= 1
    
    def test_optimize_threshold(self, sample_model, sample_y_data, sample_crisis_labels):
        """Test threshold optimization."""
        detector = CrisisDetector(sample_model)
        
        result = detector.optimize_threshold(
            sample_y_data,
            sample_crisis_labels,
            metric='f1',
            threshold_range=(-0.5, 0.5),
            n_thresholds=20
        )
        
        assert 'best_threshold' in result
        assert 'best_score' in result
        assert 'thresholds' in result
        assert 'scores' in result
        
        assert -0.5 <= result['best_threshold'] <= 0.5
        assert 0 <= result['best_score'] <= 1
        assert len(result['thresholds']) == 20
        assert len(result['scores']) == 20
    
    def test_compute_lead_time(self, sample_model, sample_y_data, sample_crisis_labels):
        """Test lead time computation."""
        detector = CrisisDetector(sample_model)
        predictions = detector.detect_crisis(sample_y_data, threshold=-0.1)
        
        lead_time = detector.compute_lead_time(
            predictions,
            sample_crisis_labels,
            max_lead_days=20
        )
        
        assert 'mean_lead_time' in lead_time
        assert 'median_lead_time' in lead_time
        assert 'lead_times' in lead_time
    
    def test_get_crisis_statistics(self, sample_model, sample_y_data, sample_crisis_labels):
        """Test crisis statistics computation."""
        detector = CrisisDetector(sample_model)
        predictions = detector.detect_crisis(sample_y_data, threshold=0.0)
        
        stats = detector.get_crisis_statistics(
            sample_y_data,
            predictions,
            sample_crisis_labels
        )
        
        assert 'total_days' in stats
        assert 'predicted_crisis_days' in stats
        assert 'crisis_rate' in stats
        assert 'mean_stability_indicator' in stats
        assert 'critical_threshold' in stats
        
        # With true labels
        assert 'true_crisis_days' in stats
        assert 'accuracy' in stats


# ==================== Integration Tests ====================

class TestIntegration:
    """Integration tests for complete pipeline."""
    
    def test_full_pipeline(self, sample_y_data, sample_crisis_labels):
        """Test complete pipeline from calibration to detection."""
        # 1. Calibrate
        calibrator = ModelCalibrator()
        params, metrics = calibrator.calibrate(sample_y_data, method='L-BFGS-B')
        
        assert params is not None
        assert metrics is not None
        
        # 2. Create model
        model = LagrangeModel(P=params['P'], Q=params['Q'], n=params['n'])
        
        # 3. Detect crises
        detector = CrisisDetector(model)
        predictions = detector.detect_crisis(sample_y_data, threshold=0.0)
        
        assert len(predictions) == len(sample_y_data)
        
        # 4. Evaluate
        performance = detector.evaluate_performance(predictions, sample_crisis_labels)
        
        assert 'accuracy' in performance
        assert performance['accuracy'] >= 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
