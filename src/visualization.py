"""
Visualization module for Market Prognosses.

This module provides plotting functions for visualizing model results,
crisis detection, and performance metrics.
"""

from typing import Optional, Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import warnings

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_timeseries(
    data: pd.DataFrame,
    y: pd.Series,
    crises: Optional[pd.Series] = None,
    predictions: Optional[pd.Series] = None,
    title: str = "Market Timeseries with Crisis Periods",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot time series with highlighted crisis periods.
    
    Args:
        data: DataFrame with price data
        y: Aggregated variable series
        crises: Optional true crisis labels
        predictions: Optional predicted crisis signals
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # Plot 1: Price
    ax1 = axes[0]
    ax1.plot(data.index, data['Close'], label='Close Price', color='blue', linewidth=1.5)
    ax1.set_ylabel('Price', fontsize=12)
    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Highlight crisis periods
    if crises is not None:
        crisis_periods = crises[crises > 0.5]
        for date in crisis_periods.index:
            ax1.axvspan(date, date, alpha=0.2, color='red')
    
    # Plot 2: Aggregated variable
    ax2 = axes[1]
    ax2.plot(y.index, y.values, label='Aggregated Variable y(t)', color='green', linewidth=1.5)
    ax2.set_ylabel('y(t)', fontsize=12)
    ax2.set_xlabel('Date', fontsize=12)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Highlight predictions
    if predictions is not None:
        pred_periods = predictions[predictions > 0.5]
        for date in pred_periods.index:
            ax2.axvspan(date, date, alpha=0.2, color='orange')
    
    # Highlight true crises
    if crises is not None:
        crisis_periods = crises[crises > 0.5]
        for date in crisis_periods.index:
            ax2.axvspan(date, date, alpha=0.2, color='red')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_parameters_evolution(
    params_df: pd.DataFrame,
    title: str = "Model Parameters Evolution",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot evolution of model parameters P, Q, n over time.
    
    Args:
        params_df: DataFrame with columns 'P', 'Q', 'n' indexed by date
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    
    # P(t)
    axes[0].plot(params_df.index, params_df['P'], label='P(t)', color='blue', linewidth=2)
    axes[0].set_ylabel('P (Mean Reversion)', fontsize=11)
    axes[0].set_title(title, fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Q(t)
    axes[1].plot(params_df.index, params_df['Q'], label='Q(t)', color='red', linewidth=2)
    axes[1].set_ylabel('Q (Amplification)', fontsize=11)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    # n(t)
    axes[2].plot(params_df.index, params_df['n'], label='n(t)', color='green', linewidth=2)
    axes[2].set_ylabel('n (Nonlinearity)', fontsize=11)
    axes[2].set_xlabel('Date', fontsize=12)
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_phase_portrait(
    y: pd.Series,
    dydt: pd.Series,
    model_trajectory: Optional[Dict[str, np.ndarray]] = None,
    title: str = "Phase Portrait",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot phase portrait (y vs dy/dt).
    
    Args:
        y: Aggregated variable values
        dydt: Time derivatives
        model_trajectory: Optional dict with 'y' and 'dydt' arrays from model
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot observed trajectory
    common_idx = y.index.intersection(dydt.index)
    ax.scatter(y.loc[common_idx], dydt.loc[common_idx], 
              alpha=0.6, s=30, c=range(len(common_idx)), 
              cmap='viridis', label='Observed', edgecolors='k', linewidth=0.5)
    
    # Plot model trajectory if provided
    if model_trajectory is not None:
        ax.plot(model_trajectory['y'], model_trajectory['dydt'], 
               'r--', linewidth=2, alpha=0.7, label='Model')
    
    # Add zero line
    ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('y(t)', fontsize=12)
    ax.set_ylabel('dy/dt', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    plt.colorbar(ax.collections[0], ax=ax, label='Time progression')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_stability_indicator(
    lambda_series: pd.Series,
    crises: Optional[pd.Series] = None,
    threshold: float = 0.0,
    title: str = "Stability Indicator λ(t)",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot stability indicator over time.
    
    Args:
        lambda_series: Stability indicator λ(t)
        crises: Optional true crisis labels
        threshold: Threshold line
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot stability indicator
    ax.plot(lambda_series.index, lambda_series.values, 
           label='λ(t)', color='blue', linewidth=1.5)
    
    # Add threshold line
    ax.axhline(threshold, color='red', linestyle='--', 
              linewidth=2, label=f'Threshold = {threshold}')
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
    
    # Shade regions
    ax.fill_between(lambda_series.index, threshold, lambda_series.values,
                    where=(lambda_series.values > threshold),
                    alpha=0.3, color='red', label='Unstable (λ > threshold)')
    ax.fill_between(lambda_series.index, threshold, lambda_series.values,
                    where=(lambda_series.values <= threshold),
                    alpha=0.3, color='green', label='Stable (λ ≤ threshold)')
    
    # Highlight true crises
    if crises is not None:
        crisis_periods = crises[crises > 0.5]
        for date in crisis_periods.index:
            ax.axvspan(date, date, alpha=0.1, color='black')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('λ(t)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_crisis_probability(
    probability: pd.Series,
    crises: Optional[pd.Series] = None,
    threshold: float = 0.5,
    title: str = "Crisis Probability",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot crisis probability over time.
    
    Args:
        probability: Crisis probability series
        crises: Optional true crisis labels
        threshold: Probability threshold for classification
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot probability
    ax.plot(probability.index, probability.values, 
           label='P(crisis)', color='orange', linewidth=1.5)
    
    # Add threshold line
    ax.axhline(threshold, color='red', linestyle='--', 
              linewidth=2, label=f'Threshold = {threshold}')
    
    # Shade high probability regions
    ax.fill_between(probability.index, threshold, probability.values,
                    where=(probability.values > threshold),
                    alpha=0.3, color='red', label='High Risk')
    
    # Highlight true crises
    if crises is not None:
        crisis_periods = crises[crises > 0.5]
        for date in crisis_periods.index:
            ax.axvspan(date, date, alpha=0.2, color='black')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Probability', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    metrics: Dict[str, float],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot confusion matrix with metrics.
    
    Args:
        cm: 2x2 confusion matrix [[TN, FP], [FN, TP]]
        metrics: Dictionary with accuracy, precision, recall, f1
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
               xticklabels=['Normal', 'Crisis'],
               yticklabels=['Normal', 'Crisis'],
               ax=ax, cbar_kws={'label': 'Count'})
    
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add metrics as text
    metrics_text = (
        f"Accuracy:  {metrics.get('accuracy', 0):.3f}\n"
        f"Precision: {metrics.get('precision', 0):.3f}\n"
        f"Recall:    {metrics.get('recall', 0):.3f}\n"
        f"F1-Score:  {metrics.get('f1', 0):.3f}\n"
        f"ROC-AUC:   {metrics.get('roc_auc', 0):.3f}"
    )
    ax.text(1.3, 0.5, metrics_text, transform=ax.transAxes,
           fontsize=11, verticalalignment='center',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_backtest_results(
    data: pd.DataFrame,
    y: pd.Series,
    predictions: pd.Series,
    crises: pd.Series,
    lambda_series: pd.Series,
    params: Dict[str, float],
    metrics: Dict[str, float],
    title: str = "Backtest Results",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Comprehensive backtest visualization.
    
    Args:
        data: Market data DataFrame
        y: Aggregated variable
        predictions: Crisis predictions
        crises: True crisis labels
        lambda_series: Stability indicator
        params: Model parameters
        metrics: Performance metrics
        title: Plot title
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Price with crisis periods
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(data.index, data['Close'], color='blue', linewidth=1.5)
    crisis_periods = crises[crises > 0.5]
    for date in crisis_periods.index:
        ax1.axvspan(date, date, alpha=0.2, color='red')
    ax1.set_ylabel('Price')
    ax1.set_title(title, fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Aggregated variable
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(y.index, y.values, color='green', linewidth=1.5)
    pred_periods = predictions[predictions > 0.5]
    for date in pred_periods.index:
        ax2.axvspan(date, date, alpha=0.2, color='orange', label='Predicted' if date == pred_periods.index[0] else '')
    for date in crisis_periods.index:
        ax2.axvspan(date, date, alpha=0.2, color='red', label='True Crisis' if date == crisis_periods.index[0] else '')
    ax2.set_ylabel('y(t)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # 3. Stability indicator
    ax3 = fig.add_subplot(gs[2, :])
    ax3.plot(lambda_series.index, lambda_series.values, color='blue', linewidth=1.5)
    ax3.axhline(0, color='red', linestyle='--', linewidth=2)
    ax3.fill_between(lambda_series.index, 0, lambda_series.values,
                    where=(lambda_series.values > 0),
                    alpha=0.3, color='red')
    ax3.set_ylabel('λ(t)')
    ax3.set_xlabel('Date')
    ax3.grid(True, alpha=0.3)
    
    # 4. Parameters
    ax4 = fig.add_subplot(gs[3, 0])
    param_names = ['P', 'Q', 'n']
    param_values = [params[k] for k in param_names]
    ax4.bar(param_names, param_values, color=['blue', 'red', 'green'], alpha=0.7)
    ax4.set_ylabel('Parameter Value')
    ax4.set_title('Model Parameters')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Metrics
    ax5 = fig.add_subplot(gs[3, 1])
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1']
    metric_values = [metrics.get(k.lower(), 0) for k in metric_names]
    bars = ax5.barh(metric_names, metric_values, color='steelblue', alpha=0.7)
    ax5.set_xlim([0, 1])
    ax5.set_xlabel('Score')
    ax5.set_title('Performance Metrics')
    ax5.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, metric_values)):
        ax5.text(value + 0.02, i, f'{value:.3f}', 
                va='center', fontsize=10)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_crisis_analysis(
    data: pd.DataFrame,
    y: pd.Series,
    params: Dict[str, float],
    predictions: pd.Series,
    crises: pd.Series,
    lambda_series: Optional[pd.Series] = None,
    metrics: Optional[Dict[str, float]] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Complete crisis analysis dashboard.
    
    Args:
        data: Market data
        y: Aggregated variable
        params: Model parameters
        predictions: Crisis predictions
        crises: True crisis labels
        lambda_series: Optional stability indicator
        metrics: Optional performance metrics
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    if lambda_series is None:
        from src.lagrange_model import LagrangeModel
        model = LagrangeModel(**params)
        lambda_series = pd.Series(
            model.stability_indicator(y.values),
            index=y.index
        )
    
    if metrics is None:
        from src.crisis_detector import CrisisDetector
        from src.lagrange_model import LagrangeModel
        model = LagrangeModel(**params)
        detector = CrisisDetector(model)
        metrics = detector.evaluate_performance(predictions, crises)
    
    return plot_backtest_results(
        data, y, predictions, crises, lambda_series, params, metrics,
        title="Crisis Analysis Dashboard",
        save_path=save_path
    )
