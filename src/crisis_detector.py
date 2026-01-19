"""
Crisis detection module for Market Prognosses.

This module provides tools for detecting market crises based on the
stability indicator from the Lagrange model.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
import warnings

from src.lagrange_model import LagrangeModel


class CrisisDetector:
    """
    Crisis detector based on Lagrange model stability analysis.
    
    Uses the stability indicator λ(y) = -P + n*Q*y^(n-1) to detect crises:
        - λ < 0: Stable (normal market)
        - λ ≈ 0: Critical (approaching crisis)
        - λ > 0: Unstable (crisis)
    
    Example:
        >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
        >>> detector = CrisisDetector(model)
        >>> y_data = pd.Series([0.1, 0.15, 0.2, 0.25, 0.3])
        >>> signals = detector.detect_crisis(y_data, threshold=0.0)
        >>> print(signals)
    """
    
    def __init__(self, model: LagrangeModel):
        """
        Initialize crisis detector.
        
        Args:
            model: Calibrated LagrangeModel instance
        """
        self.model = model
        self.detection_history = []
    
    def compute_stability_indicator(self, y: pd.Series) -> pd.Series:
        """
        Compute stability indicator λ(y) = -P + n*Q*y^(n-1).
        
        Args:
            y: Time series of aggregated variable
            
        Returns:
            Series of stability indicators
            - λ < 0: Stable
            - λ ≈ 0: Critical
            - λ > 0: Unstable (crisis)
            
        Example:
            >>> detector = CrisisDetector(model)
            >>> lambda_series = detector.compute_stability_indicator(y_data)
        """
        y_values = y.values
        lambda_values = self.model.stability_indicator(y_values)
        
        lambda_series = pd.Series(lambda_values, index=y.index, name='stability_indicator')
        return lambda_series
    
    def detect_crisis(
        self,
        y: pd.Series,
        threshold: float = 0.0,
        return_probability: bool = False
    ) -> pd.Series:
        """
        Detect crisis periods based on stability indicator.
        
        Args:
            y: Time series of aggregated variable
            threshold: Threshold for crisis detection (default: 0.0)
                - Values above threshold indicate crisis
            return_probability: If True, return probability instead of binary signal
            
        Returns:
            Series of crisis signals (binary or probability)
            
        Example:
            >>> signals = detector.detect_crisis(y_data, threshold=0.0)
            >>> print(f"Crisis days: {signals.sum()}")
        """
        lambda_series = self.compute_stability_indicator(y)
        
        if return_probability:
            # Convert to probability using sigmoid-like function
            # P(crisis) = 1 / (1 + exp(-k*λ)) where k is scaling factor
            k = 10.0  # Scaling factor
            prob = 1.0 / (1.0 + np.exp(-k * lambda_series))
            return pd.Series(prob, index=y.index, name='crisis_probability')
        else:
            # Binary signal
            crisis_signal = (lambda_series > threshold).astype(int)
            return pd.Series(crisis_signal, index=y.index, name='crisis_signal')
    
    def evaluate_performance(
        self,
        predictions: pd.Series,
        true_labels: pd.Series,
        return_confusion: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate crisis detection performance.
        
        Args:
            predictions: Predicted crisis signals (0 or 1)
            true_labels: True crisis labels (0 or 1)
            return_confusion: If True, include confusion matrix
            
        Returns:
            Dictionary with metrics:
                - accuracy: Overall accuracy
                - precision: True positives / (True positives + False positives)
                - recall: True positives / (True positives + False negatives)
                - f1: Harmonic mean of precision and recall
                - roc_auc: ROC AUC score (if predictions are probabilities)
                - confusion_matrix: 2x2 matrix [[TN, FP], [FN, TP]]
                
        Example:
            >>> performance = detector.evaluate_performance(predictions, true_crises)
            >>> print(f"F1 Score: {performance['f1']:.3f}")
        """
        # Align data
        common_index = predictions.index.intersection(true_labels.index)
        if len(common_index) == 0:
            raise ValueError("No common indices between predictions and true labels")
        
        y_pred = predictions.loc[common_index].values
        y_true = true_labels.loc[common_index].values
        
        # Ensure binary labels
        y_true_binary = (y_true > 0.5).astype(int)
        
        # Check if predictions are probabilities or binary
        is_probability = (y_pred.min() >= 0) and (y_pred.max() <= 1) and not np.all(np.isin(y_pred, [0, 1]))
        
        if is_probability:
            y_pred_binary = (y_pred > 0.5).astype(int)
        else:
            y_pred_binary = (y_pred > 0.5).astype(int)
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(y_true_binary, y_pred_binary),
            'precision': precision_score(y_true_binary, y_pred_binary, zero_division=0),
            'recall': recall_score(y_true_binary, y_pred_binary, zero_division=0),
            'f1': f1_score(y_true_binary, y_pred_binary, zero_division=0)
        }
        
        # ROC AUC (only if we have both classes)
        if len(np.unique(y_true_binary)) > 1:
            try:
                if is_probability:
                    metrics['roc_auc'] = roc_auc_score(y_true_binary, y_pred)
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true_binary, y_pred_binary)
            except Exception:
                metrics['roc_auc'] = np.nan
        else:
            metrics['roc_auc'] = np.nan
        
        # Confusion matrix
        if return_confusion:
            cm = confusion_matrix(y_true_binary, y_pred_binary)
            metrics['confusion_matrix'] = cm.tolist()
        
        return metrics
    
    def optimize_threshold(
        self,
        y: pd.Series,
        true_labels: pd.Series,
        metric: str = 'f1',
        threshold_range: Tuple[float, float] = (-0.5, 0.5),
        n_thresholds: int = 100
    ) -> Dict[str, float]:
        """
        Optimize detection threshold to maximize performance metric.
        
        Args:
            y: Time series of aggregated variable
            true_labels: True crisis labels
            metric: Metric to optimize ('f1', 'accuracy', 'precision', 'recall')
            threshold_range: Range of thresholds to test
            n_thresholds: Number of thresholds to test
            
        Returns:
            Dictionary with 'best_threshold', 'best_score', and 'scores' array
            
        Example:
            >>> result = detector.optimize_threshold(y_data, true_crises, metric='f1')
            >>> print(f"Best threshold: {result['best_threshold']:.4f}")
        """
        lambda_series = self.compute_stability_indicator(y)
        
        # Align data
        common_index = lambda_series.index.intersection(true_labels.index)
        if len(common_index) == 0:
            raise ValueError("No common indices between data and true labels")
        
        lambda_values = lambda_series.loc[common_index].values
        y_true = (true_labels.loc[common_index].values > 0.5).astype(int)
        
        # Test different thresholds
        thresholds = np.linspace(threshold_range[0], threshold_range[1], n_thresholds)
        scores = []
        
        for threshold in thresholds:
            y_pred = (lambda_values > threshold).astype(int)
            
            if metric == 'f1':
                score = f1_score(y_true, y_pred, zero_division=0)
            elif metric == 'accuracy':
                score = accuracy_score(y_true, y_pred)
            elif metric == 'precision':
                score = precision_score(y_true, y_pred, zero_division=0)
            elif metric == 'recall':
                score = recall_score(y_true, y_pred, zero_division=0)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            scores.append(score)
        
        scores = np.array(scores)
        best_idx = np.argmax(scores)
        best_threshold = thresholds[best_idx]
        best_score = scores[best_idx]
        
        return {
            'best_threshold': best_threshold,
            'best_score': best_score,
            'thresholds': thresholds,
            'scores': scores
        }
    
    def compute_lead_time(
        self,
        predictions: pd.Series,
        true_labels: pd.Series,
        max_lead_days: int = 30
    ) -> Dict[str, float]:
        """
        Compute lead time (days before crisis that signal is generated).
        
        Args:
            predictions: Predicted crisis signals
            true_labels: True crisis labels
            max_lead_days: Maximum lead time to consider (days)
            
        Returns:
            Dictionary with 'mean_lead_time', 'median_lead_time', 'lead_times' list
            
        Example:
            >>> lead_time = detector.compute_lead_time(predictions, true_crises)
            >>> print(f"Average lead time: {lead_time['mean_lead_time']:.1f} days")
        """
        # Align data
        common_index = predictions.index.intersection(true_labels.index)
        if len(common_index) == 0:
            raise ValueError("No common indices between predictions and true labels")
        
        pred = predictions.loc[common_index]
        true = true_labels.loc[common_index]
        
        # Find true crisis start dates
        crisis_starts = []
        in_crisis = False
        for i in range(len(true)):
            if true.iloc[i] > 0.5 and not in_crisis:
                crisis_starts.append(i)
                in_crisis = True
            elif true.iloc[i] <= 0.5:
                in_crisis = False
        
        if not crisis_starts:
            warnings.warn("No crisis periods found in true labels")
            return {
                'mean_lead_time': np.nan,
                'median_lead_time': np.nan,
                'lead_times': []
            }
        
        # For each crisis, find when it was first predicted
        lead_times = []
        for crisis_idx in crisis_starts:
            # Look back up to max_lead_days
            start_idx = max(0, crisis_idx - max_lead_days)
            window = pred.iloc[start_idx:crisis_idx]
            
            # Find first prediction in this window
            predicted_indices = np.where(window.values > 0.5)[0]
            if len(predicted_indices) > 0:
                first_pred_idx = start_idx + predicted_indices[0]
                lead_time = crisis_idx - first_pred_idx
                lead_times.append(lead_time)
        
        if not lead_times:
            warnings.warn("No predictions found before crisis periods")
            return {
                'mean_lead_time': 0.0,
                'median_lead_time': 0.0,
                'lead_times': []
            }
        
        return {
            'mean_lead_time': np.mean(lead_times),
            'median_lead_time': np.median(lead_times),
            'lead_times': lead_times
        }
    
    def get_crisis_statistics(
        self,
        y: pd.Series,
        predictions: pd.Series,
        true_labels: Optional[pd.Series] = None
    ) -> Dict[str, any]:
        """
        Get comprehensive crisis statistics.
        
        Args:
            y: Time series of aggregated variable
            predictions: Predicted crisis signals
            true_labels: Optional true crisis labels for comparison
            
        Returns:
            Dictionary with various statistics
        """
        lambda_series = self.compute_stability_indicator(y)
        
        stats = {
            'total_days': len(y),
            'predicted_crisis_days': predictions.sum(),
            'crisis_rate': predictions.mean(),
            'mean_stability_indicator': lambda_series.mean(),
            'max_stability_indicator': lambda_series.max(),
            'min_stability_indicator': lambda_series.min(),
            'critical_threshold': self.model.critical_threshold()
        }
        
        if true_labels is not None:
            stats['true_crisis_days'] = true_labels.sum()
            stats['true_crisis_rate'] = true_labels.mean()
            
            # Performance metrics
            performance = self.evaluate_performance(predictions, true_labels)
            stats.update(performance)
        
        return stats
