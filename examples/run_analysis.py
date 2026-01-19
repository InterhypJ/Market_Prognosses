#!/usr/bin/env python3
"""
Command-line interface for Market Prognosses analysis.

This script provides a complete pipeline for crisis prediction:
1. Load market data
2. Compute aggregated variable
3. Identify historical crises
4. Calibrate model
5. Detect crises
6. Evaluate performance
7. Visualize results
8. Save outputs

Example:
    python examples/run_analysis.py --ticker ^GSPC --start 2005-01-01 --end 2025-01-01
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime
import warnings

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from src.data_loader import (
    load_market_data,
    compute_aggregated_variable,
    identify_crisis_periods,
    split_train_test
)
from src.lagrange_model import LagrangeModel
from src.calibration import ModelCalibrator
from src.crisis_detector import CrisisDetector
from src.visualization import (
    plot_timeseries,
    plot_stability_indicator,
    plot_crisis_probability,
    plot_confusion_matrix,
    plot_backtest_results,
    plot_parameters_evolution
)

warnings.filterwarnings('ignore')


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Market Crisis Prediction using Lagrange Equation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data parameters
    parser.add_argument('--ticker', type=str, default='^GSPC',
                       help='Stock ticker symbol (e.g., ^GSPC, ^VIX)')
    parser.add_argument('--start', type=str, default='2005-01-01',
                       help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None,
                       help='End date (YYYY-MM-DD), None for today')
    parser.add_argument('--interval', type=str, default='1d',
                       help='Data interval (1d, 1wk, 1mo)')
    
    # Variable parameters
    parser.add_argument('--window', type=int, default=30,
                       help='Rolling window for volatility calculation (days)')
    parser.add_argument('--var-type', type=str, default='volatility',
                       choices=['volatility', 'returns', 'log_volatility', 'risk_index'],
                       help='Type of aggregated variable')
    parser.add_argument('--vol-method', type=str, default='std',
                       choices=['std', 'parkinson', 'garman_klass'],
                       help='Volatility estimation method')
    
    # Crisis identification
    parser.add_argument('--drawdown-threshold', type=float, default=-0.15,
                       help='Drawdown threshold for crisis identification (e.g., -0.15 = -15%%)')
    parser.add_argument('--crisis-window', type=int, default=60,
                       help='Minimum crisis duration (days)')
    
    # Model calibration
    parser.add_argument('--train-end', type=str, default='2015-12-31',
                       help='Training set end date (YYYY-MM-DD)')
    parser.add_argument('--method', type=str, default='differential_evolution',
                       choices=['differential_evolution', 'L-BFGS-B', 'Nelder-Mead'],
                       help='Calibration optimization method')
    parser.add_argument('--rolling', action='store_true',
                       help='Perform rolling calibration')
    parser.add_argument('--rolling-window', type=int, default=252,
                       help='Rolling calibration window (days)')
    parser.add_argument('--rolling-step', type=int, default=21,
                       help='Rolling calibration step (days)')
    
    # Detection
    parser.add_argument('--threshold', type=float, default=0.0,
                       help='Crisis detection threshold for λ(t)')
    parser.add_argument('--optimize-threshold', action='store_true',
                       help='Optimize detection threshold')
    
    # Output
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--save-plots', action='store_true', default=True,
                       help='Save plots to output directory')
    parser.add_argument('--show-plots', action='store_true',
                       help='Display plots interactively')
    
    # Misc
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed progress information')
    
    return parser.parse_args()


def print_separator(char='=', length=80):
    """Print separator line."""
    print(char * length)


def main():
    """Main analysis pipeline."""
    args = parse_arguments()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    if args.verbose:
        print_separator()
        print("MARKET CRISIS PREDICTION - LAGRANGE MODEL")
        print_separator()
        print(f"Ticker: {args.ticker}")
        print(f"Period: {args.start} to {args.end or 'today'}")
        print(f"Output: {output_dir}")
        print_separator()
    
    # Step 1: Load data
    if args.verbose:
        print("\n[1/8] Loading market data...")
    
    try:
        data = load_market_data(
            ticker=args.ticker,
            start=args.start,
            end=args.end,
            interval=args.interval
        )
        if args.verbose:
            print(f"  ✓ Loaded {len(data)} data points from {data.index[0]} to {data.index[-1]}")
    except Exception as e:
        print(f"ERROR: Failed to load data: {e}")
        return 1
    
    # Step 2: Compute aggregated variable
    if args.verbose:
        print("\n[2/8] Computing aggregated variable...")
    
    try:
        y_data = compute_aggregated_variable(
            data,
            method=args.var_type,
            window=args.window,
            volatility_method=args.vol_method
        )
        if args.verbose:
            print(f"  ✓ Computed {args.var_type} with window={args.window}")
            print(f"  ✓ Mean: {y_data.mean():.6f}, Std: {y_data.std():.6f}")
    except Exception as e:
        print(f"ERROR: Failed to compute aggregated variable: {e}")
        return 1
    
    # Step 3: Identify historical crises
    if args.verbose:
        print("\n[3/8] Identifying historical crises...")
    
    try:
        crises = identify_crisis_periods(
            data,
            threshold=args.drawdown_threshold,
            window=args.crisis_window
        )
        n_crisis_days = crises.sum()
        crisis_rate = crises.mean()
        if args.verbose:
            print(f"  ✓ Identified {n_crisis_days} crisis days ({crisis_rate:.2%} of total)")
    except Exception as e:
        print(f"ERROR: Failed to identify crises: {e}")
        return 1
    
    # Step 4: Split train/test
    if args.verbose:
        print("\n[4/8] Splitting data into train/test sets...")
    
    try:
        y_train, y_test = split_train_test(y_data, split_date=args.train_end)
        crises_train, crises_test = split_train_test(crises, split_date=args.train_end)
        
        if args.verbose:
            print(f"  ✓ Train: {len(y_train)} points ({y_train.index[0]} to {y_train.index[-1]})")
            print(f"  ✓ Test:  {len(y_test)} points ({y_test.index[0]} to {y_test.index[-1]})")
    except Exception as e:
        print(f"ERROR: Failed to split data: {e}")
        return 1
    
    # Step 5: Calibrate model
    if args.verbose:
        print(f"\n[5/8] Calibrating model (method: {args.method})...")
    
    try:
        calibrator = ModelCalibrator()
        
        if args.rolling:
            if args.verbose:
                print(f"  Rolling calibration: window={args.rolling_window}, step={args.rolling_step}")
            
            params_df = calibrator.rolling_calibration(
                y_data,
                window=args.rolling_window,
                step=args.rolling_step,
                method=args.method
            )
            
            # Use last parameters for test set
            params = {
                'P': params_df['P'].iloc[-1],
                'Q': params_df['Q'].iloc[-1],
                'n': params_df['n'].iloc[-1]
            }
            metrics = {
                'loss': params_df['loss'].iloc[-1],
                'r_squared': params_df['r_squared'].iloc[-1]
            }
            
            # Save parameters evolution
            params_df.to_csv(output_dir / 'parameters_evolution.csv')
            
            if args.verbose:
                print(f"  ✓ Rolling calibration completed ({len(params_df)} windows)")
        else:
            params, metrics = calibrator.calibrate(y_train, method=args.method)
        
        if args.verbose:
            print(f"  ✓ Parameters: P={params['P']:.6f}, Q={params['Q']:.6f}, n={params['n']:.6f}")
            print(f"  ✓ Loss: {metrics['loss']:.6e}, R²: {metrics['r_squared']:.4f}")
        
        # Save parameters
        params_series = pd.Series(params)
        params_series.to_csv(output_dir / 'model_parameters.csv')
        
    except Exception as e:
        print(f"ERROR: Failed to calibrate model: {e}")
        return 1
    
    # Step 6: Create model and detector
    if args.verbose:
        print("\n[6/8] Creating model and detector...")
    
    try:
        model = LagrangeModel(P=params['P'], Q=params['Q'], n=params['n'])
        detector = CrisisDetector(model)
        
        # Compute stability indicator
        lambda_series = detector.compute_stability_indicator(y_data)
        
        if args.verbose:
            print(f"  ✓ Critical threshold: {model.critical_threshold():.6f}")
            print(f"  ✓ Stability indicator range: [{lambda_series.min():.4f}, {lambda_series.max():.4f}]")
    except Exception as e:
        print(f"ERROR: Failed to create model: {e}")
        return 1
    
    # Step 7: Detect crises
    if args.verbose:
        print("\n[7/8] Detecting crises...")
    
    try:
        # Optimize threshold if requested
        if args.optimize_threshold:
            if args.verbose:
                print("  Optimizing detection threshold...")
            
            opt_result = detector.optimize_threshold(
                y_test,
                crises_test,
                metric='f1',
                threshold_range=(-0.5, 0.5),
                n_thresholds=100
            )
            threshold = opt_result['best_threshold']
            
            if args.verbose:
                print(f"  ✓ Optimal threshold: {threshold:.4f} (F1={opt_result['best_score']:.4f})")
        else:
            threshold = args.threshold
        
        # Generate predictions
        predictions = detector.detect_crisis(y_data, threshold=threshold)
        probability = detector.detect_crisis(y_data, threshold=threshold, return_probability=True)
        
        # Align with test set
        predictions_test = predictions.loc[y_test.index]
        
        if args.verbose:
            print(f"  ✓ Predicted {predictions_test.sum()} crisis days on test set")
        
        # Save predictions
        results_df = pd.DataFrame({
            'y': y_data,
            'lambda': lambda_series,
            'prediction': predictions,
            'probability': probability,
            'true_crisis': crises
        })
        results_df.to_csv(output_dir / 'predictions.csv')
        
    except Exception as e:
        print(f"ERROR: Failed to detect crises: {e}")
        return 1
    
    # Step 8: Evaluate performance
    if args.verbose:
        print("\n[8/8] Evaluating performance...")
    
    try:
        performance = detector.evaluate_performance(predictions_test, crises_test)
        
        if args.verbose:
            print(f"  ✓ Accuracy:  {performance['accuracy']:.4f}")
            print(f"  ✓ Precision: {performance['precision']:.4f}")
            print(f"  ✓ Recall:    {performance['recall']:.4f}")
            print(f"  ✓ F1-Score:  {performance['f1']:.4f}")
            if not np.isnan(performance['roc_auc']):
                print(f"  ✓ ROC-AUC:   {performance['roc_auc']:.4f}")
        
        # Save metrics
        metrics_df = pd.Series(performance)
        metrics_df.to_csv(output_dir / 'metrics.csv')
        
        # Compute lead time
        try:
            lead_time = detector.compute_lead_time(predictions_test, crises_test)
            if not np.isnan(lead_time['mean_lead_time']):
                if args.verbose:
                    print(f"  ✓ Mean lead time: {lead_time['mean_lead_time']:.1f} days")
        except:
            pass
        
    except Exception as e:
        print(f"ERROR: Failed to evaluate performance: {e}")
        return 1
    
    # Step 9: Generate plots
    if args.save_plots or args.show_plots:
        if args.verbose:
            print("\nGenerating visualizations...")
        
        try:
            import matplotlib
            if not args.show_plots:
                matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
            
            # 1. Timeseries
            fig1 = plot_timeseries(
                data, y_data, crises, predictions,
                title=f"{args.ticker} - Market Analysis",
                save_path=output_dir / 'timeseries.png' if args.save_plots else None
            )
            
            # 2. Stability indicator
            fig2 = plot_stability_indicator(
                lambda_series, crises, threshold=threshold,
                save_path=output_dir / 'stability_indicator.png' if args.save_plots else None
            )
            
            # 3. Crisis probability
            fig3 = plot_crisis_probability(
                probability, crises,
                save_path=output_dir / 'crisis_probability.png' if args.save_plots else None
            )
            
            # 4. Confusion matrix
            if 'confusion_matrix' in performance:
                cm = np.array(performance['confusion_matrix'])
                fig4 = plot_confusion_matrix(
                    cm, performance,
                    save_path=output_dir / 'confusion_matrix.png' if args.save_plots else None
                )
            
            # 5. Backtest results
            fig5 = plot_backtest_results(
                data, y_data, predictions, crises, lambda_series,
                params, performance,
                title=f"{args.ticker} - Backtest Results",
                save_path=output_dir / 'backtest_results.png' if args.save_plots else None
            )
            
            # 6. Parameters evolution (if rolling)
            if args.rolling:
                fig6 = plot_parameters_evolution(
                    params_df,
                    save_path=output_dir / 'parameters_evolution.png' if args.save_plots else None
                )
            
            if args.save_plots:
                if args.verbose:
                    print(f"  ✓ Saved plots to {output_dir}")
            
            if args.show_plots:
                plt.show()
            else:
                plt.close('all')
                
        except Exception as e:
            print(f"WARNING: Failed to generate plots: {e}")
    
    # Summary
    if args.verbose:
        print_separator()
        print("ANALYSIS COMPLETED SUCCESSFULLY")
        print_separator()
        print(f"Results saved to: {output_dir}")
        print(f"  - predictions.csv: Time series with predictions")
        print(f"  - model_parameters.csv: Calibrated parameters")
        print(f"  - metrics.csv: Performance metrics")
        if args.save_plots:
            print(f"  - *.png: Visualization plots")
        print_separator()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
