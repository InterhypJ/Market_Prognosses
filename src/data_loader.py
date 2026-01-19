"""
Data loading and preprocessing module for Market Prognosses.

This module provides functions for:
- Loading market data from Yahoo Finance
- Computing returns and volatility
- Creating aggregated variables for modeling
- Identifying crisis periods
- Splitting data into train/test sets
"""

import warnings
from typing import Optional, Tuple, Dict, List
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf


def load_market_data(
    ticker: str = "^GSPC",
    start: str = "2005-01-01",
    end: Optional[str] = None,
    interval: str = "1d"
) -> pd.DataFrame:
    """
    Load market data from Yahoo Finance.
    
    Args:
        ticker: Ticker symbol (e.g., '^GSPC' for S&P 500, '^VIX' for VIX)
        start: Start date in 'YYYY-MM-DD' format
        end: End date in 'YYYY-MM-DD' format (None for today)
        interval: Data interval ('1d', '1wk', '1mo')
        
    Returns:
        DataFrame with columns: Open, High, Low, Close, Adj Close, Volume
        
    Example:
        >>> data = load_market_data('^GSPC', '2020-01-01', '2021-01-01')
        >>> print(data.head())
    """
    try:
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")
            
        # Download data
        data = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
        
        if data.empty:
            raise ValueError(f"No data retrieved for ticker {ticker}")
            
        # Ensure index is datetime
        data.index = pd.to_datetime(data.index)
        
        return data
        
    except Exception as e:
        raise RuntimeError(f"Failed to load data for {ticker}: {str(e)}")


def compute_returns(
    data: pd.DataFrame,
    price_column: str = "Close",
    log_returns: bool = True
) -> pd.Series:
    """
    Compute returns from price data.
    
    Args:
        data: DataFrame with price data
        price_column: Column name for prices
        log_returns: If True, compute log returns; otherwise simple returns
        
    Returns:
        Series of returns
        
    Example:
        >>> returns = compute_returns(data, log_returns=True)
    """
    prices = data[price_column]
    
    if log_returns:
        # Log returns: ln(P_t / P_{t-1})
        returns = np.log(prices / prices.shift(1))
    else:
        # Simple returns: (P_t - P_{t-1}) / P_{t-1}
        returns = prices.pct_change()
        
    return returns.dropna()


def compute_volatility(
    data: pd.DataFrame,
    window: int = 30,
    method: str = "std"
) -> pd.Series:
    """
    Compute realized volatility.
    
    Args:
        data: DataFrame with OHLC data
        window: Rolling window size (days)
        method: Volatility estimation method
            - 'std': Standard deviation of returns
            - 'parkinson': Parkinson's high-low estimator
            - 'garman_klass': Garman-Klass estimator
            
    Returns:
        Series of volatility estimates
        
    Example:
        >>> volatility = compute_volatility(data, window=30, method='std')
    """
    if method == "std":
        # Standard deviation of log returns
        returns = compute_returns(data, log_returns=True)
        volatility = returns.rolling(window=window).std() * np.sqrt(252)
        
    elif method == "parkinson":
        # Parkinson's high-low estimator
        # σ² = (1/(4*ln(2))) * E[(ln(H/L))²]
        hl_ratio = np.log(data['High'] / data['Low'])
        volatility = hl_ratio.rolling(window=window).apply(
            lambda x: np.sqrt((1 / (4 * np.log(2))) * np.mean(x**2))
        ) * np.sqrt(252)
        
    elif method == "garman_klass":
        # Garman-Klass estimator
        # σ² = 0.5*(ln(H/L))² - (2*ln(2)-1)*(ln(C/O))²
        hl = np.log(data['High'] / data['Low'])**2
        co = np.log(data['Close'] / data['Open'])**2
        
        volatility = np.sqrt(
            0.5 * hl.rolling(window=window).mean() - 
            (2 * np.log(2) - 1) * co.rolling(window=window).mean()
        ) * np.sqrt(252)
        
    else:
        raise ValueError(f"Unknown volatility method: {method}")
        
    return volatility.dropna()


def compute_aggregated_variable(
    data: pd.DataFrame,
    method: str = "volatility",
    window: int = 30,
    volatility_method: str = "std"
) -> pd.Series:
    """
    Compute aggregated variable y(t) for modeling.
    
    Args:
        data: DataFrame with market data
        method: Type of aggregated variable
            - 'volatility': Realized volatility
            - 'returns': Absolute returns
            - 'log_volatility': Log of volatility
            - 'risk_index': Custom risk index
        window: Rolling window for computation
        volatility_method: Method for volatility calculation
        
    Returns:
        Series of aggregated variable y(t)
        
    Example:
        >>> y = compute_aggregated_variable(data, method='volatility', window=30)
    """
    if method == "volatility":
        y = compute_volatility(data, window=window, method=volatility_method)
        
    elif method == "returns":
        returns = compute_returns(data, log_returns=True)
        y = returns.abs().rolling(window=window).mean()
        
    elif method == "log_volatility":
        vol = compute_volatility(data, window=window, method=volatility_method)
        y = np.log(vol + 1e-10)  # Add small constant to avoid log(0)
        
    elif method == "risk_index":
        # Custom risk index: combination of volatility and drawdown
        vol = compute_volatility(data, window=window, method=volatility_method)
        returns = compute_returns(data, log_returns=True)
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        y = vol * (1 - drawdown).rolling(window=window).mean()
        
    else:
        raise ValueError(f"Unknown aggregated variable method: {method}")
        
    return y.dropna()


def identify_crisis_periods(
    data: pd.DataFrame,
    threshold: float = -0.15,
    window: int = 60,
    price_column: str = "Close"
) -> pd.Series:
    """
    Identify crisis periods based on drawdowns.
    
    A crisis is defined as a period where the drawdown exceeds the threshold.
    
    Args:
        data: DataFrame with price data
        threshold: Drawdown threshold (negative value, e.g., -0.15 for -15%)
        window: Minimum duration to consider as crisis (days)
        price_column: Column name for prices
        
    Returns:
        Boolean Series indicating crisis periods (True = crisis)
        
    Example:
        >>> crises = identify_crisis_periods(data, threshold=-0.15)
        >>> print(f"Crisis days: {crises.sum()}")
    """
    prices = data[price_column]
    
    # Compute cumulative returns
    returns = compute_returns(data, price_column=price_column, log_returns=True)
    cumulative = (1 + returns).cumprod()
    
    # Compute running maximum
    running_max = cumulative.expanding().max()
    
    # Compute drawdown
    drawdown = (cumulative - running_max) / running_max
    
    # Identify crisis periods (drawdown below threshold)
    crisis = drawdown < threshold
    
    # Apply minimum duration filter
    if window > 1:
        crisis = crisis.rolling(window=window, min_periods=1).max().astype(bool)
    
    return crisis


def split_train_test(
    data: pd.DataFrame,
    split_date: str = "2015-12-31",
    y_column: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into training and testing sets.
    
    Args:
        data: DataFrame to split (or Series if y_column is None)
        split_date: Date to split on (inclusive in training set)
        y_column: Optional column name if splitting DataFrame
        
    Returns:
        Tuple of (train_data, test_data)
        
    Example:
        >>> train, test = split_train_test(data, split_date='2015-12-31')
        >>> print(f"Train: {len(train)}, Test: {len(test)}")
    """
    split_date = pd.to_datetime(split_date)
    
    if y_column is not None:
        # Split specific column
        train = data.loc[data.index <= split_date, y_column]
        test = data.loc[data.index > split_date, y_column]
    else:
        # Split entire DataFrame/Series
        train = data[data.index <= split_date]
        test = data[data.index > split_date]
        
    if len(train) == 0:
        warnings.warn("Training set is empty. Check split_date.")
    if len(test) == 0:
        warnings.warn("Test set is empty. Check split_date.")
        
    return train, test


def compute_drawdown(
    data: pd.DataFrame,
    price_column: str = "Close"
) -> pd.Series:
    """
    Compute drawdown series.
    
    Args:
        data: DataFrame with price data
        price_column: Column name for prices
        
    Returns:
        Series of drawdown values (negative values)
        
    Example:
        >>> dd = compute_drawdown(data)
        >>> print(f"Max drawdown: {dd.min():.2%}")
    """
    prices = data[price_column]
    returns = compute_returns(data, price_column=price_column, log_returns=True)
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    
    return drawdown


def preprocess_data(
    data: pd.DataFrame,
    fill_method: str = "ffill",
    remove_outliers: bool = False,
    outlier_std: float = 5.0
) -> pd.DataFrame:
    """
    Preprocess market data (handle missing values, outliers).
    
    Args:
        data: Raw market data
        fill_method: Method to fill missing values ('ffill', 'bfill', 'interpolate')
        remove_outliers: Whether to remove outliers
        outlier_std: Number of standard deviations for outlier detection
        
    Returns:
        Preprocessed DataFrame
        
    Example:
        >>> clean_data = preprocess_data(data, fill_method='ffill')
    """
    data = data.copy()
    
    # Handle missing values
    if fill_method == "ffill":
        data = data.fillna(method='ffill')
    elif fill_method == "bfill":
        data = data.fillna(method='bfill')
    elif fill_method == "interpolate":
        data = data.interpolate(method='linear')
    
    # Remove outliers if requested
    if remove_outliers:
        returns = compute_returns(data, log_returns=True)
        mean = returns.mean()
        std = returns.std()
        outliers = np.abs(returns - mean) > (outlier_std * std)
        
        if outliers.any():
            warnings.warn(f"Removing {outliers.sum()} outlier(s)")
            # Replace outliers with NaN and forward fill
            data.loc[outliers[outliers].index] = np.nan
            data = data.fillna(method='ffill')
    
    return data
