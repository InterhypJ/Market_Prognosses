"""
Lagrange equation model implementation for Market Prognosses.

This module implements the Lagrange equation for modeling market dynamics:
    dy/dt = -P*y + Q*y^n

Where:
    - y(t): Aggregated variable (volatility, risk index)
    - P: Linear mean reversion coefficient
    - Q: Nonlinear amplification coefficient
    - n: Nonlinearity exponent
"""

from typing import Dict, Tuple, Optional, List
import numpy as np
from scipy.integrate import solve_ivp
import warnings


class LagrangeModel:
    """
    Lagrange equation model for market dynamics.
    
    The model describes the evolution of an aggregated market variable y(t)
    through the differential equation:
        dy/dt = -P*y + Q*y^n
    
    Attributes:
        P: Linear mean reversion coefficient (P > 0)
        Q: Nonlinear amplification coefficient (Q > 0)
        n: Nonlinearity exponent (n > 1 for crisis modeling)
    
    Example:
        >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
        >>> y0 = 0.2
        >>> dydt = model.derivative(y0)
        >>> print(f"dy/dt at y={y0}: {dydt:.6f}")
    """
    
    def __init__(self, P: float, Q: float, n: float):
        """
        Initialize Lagrange model.
        
        Args:
            P: Linear mean reversion coefficient (must be > 0)
            Q: Nonlinear amplification coefficient (must be > 0)
            n: Nonlinearity exponent (must be > 1)
            
        Raises:
            ValueError: If parameters are invalid
        """
        if P <= 0:
            raise ValueError(f"P must be positive, got {P}")
        if Q <= 0:
            raise ValueError(f"Q must be positive, got {Q}")
        if n <= 1:
            raise ValueError(f"n must be greater than 1, got {n}")
            
        self.P = P
        self.Q = Q
        self.n = n
    
    def derivative(self, y: float) -> float:
        """
        Compute dy/dt = -P*y + Q*y^n.
        
        Args:
            y: Current value of aggregated variable
            
        Returns:
            Time derivative dy/dt
            
        Example:
            >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
            >>> dydt = model.derivative(0.2)
        """
        if y < 0:
            warnings.warn(f"Negative y value: {y}. Setting to 0.")
            y = 0
            
        return -self.P * y + self.Q * (y ** self.n)
    
    def derivative_array(self, y: np.ndarray) -> np.ndarray:
        """
        Compute dy/dt for array of y values.
        
        Args:
            y: Array of aggregated variable values
            
        Returns:
            Array of time derivatives
        """
        y = np.maximum(y, 0)  # Ensure non-negative
        return -self.P * y + self.Q * (y ** self.n)
    
    def solve_ode(
        self,
        y0: float,
        t_span: Tuple[float, float],
        t_eval: Optional[np.ndarray] = None,
        method: str = 'RK45'
    ) -> Dict[str, np.ndarray]:
        """
        Solve the ODE numerically using scipy.integrate.solve_ivp.
        
        Args:
            y0: Initial condition
            t_span: Time span (t_start, t_end)
            t_eval: Optional array of time points for evaluation
            method: Integration method ('RK45', 'RK23', 'DOP853', 'BDF', 'LSODA')
            
        Returns:
            Dictionary with keys 't' (time points) and 'y' (solution)
            
        Example:
            >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
            >>> sol = model.solve_ode(y0=0.1, t_span=(0, 100), t_eval=np.linspace(0, 100, 1000))
            >>> print(f"Final value: {sol['y'][-1]:.6f}")
        """
        def dydt(t, y):
            return self.derivative(y[0])
        
        try:
            solution = solve_ivp(
                dydt,
                t_span=t_span,
                y0=[y0],
                method=method,
                t_eval=t_eval,
                dense_output=False
            )
            
            if not solution.success:
                warnings.warn(f"ODE solver failed: {solution.message}")
                
            return {
                't': solution.t,
                'y': solution.y[0]
            }
            
        except Exception as e:
            raise RuntimeError(f"ODE solving failed: {str(e)}")
    
    def stationary_points(self) -> Dict[str, float]:
        """
        Find stationary points (dy/dt = 0).
        
        The equation dy/dt = -P*y + Q*y^n = 0 has solutions:
            - y* = 0 (trivial equilibrium)
            - y* = (P/Q)^(1/(n-1)) (non-trivial equilibrium)
        
        Returns:
            Dictionary with 'trivial' and 'non_trivial' equilibria
            
        Example:
            >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
            >>> eq = model.stationary_points()
            >>> print(f"Non-trivial equilibrium: {eq['non_trivial']:.6f}")
        """
        y_trivial = 0.0
        y_non_trivial = (self.P / self.Q) ** (1.0 / (self.n - 1))
        
        return {
            'trivial': y_trivial,
            'non_trivial': y_non_trivial
        }
    
    def stability_analysis(self, y: float) -> Dict[str, float]:
        """
        Analyze stability through linearization.
        
        The stability is determined by the eigenvalue:
            λ(y) = -P + n*Q*y^(n-1)
        
        - λ < 0: Stable (system returns to equilibrium)
        - λ ≈ 0: Critical (bifurcation point)
        - λ > 0: Unstable (system diverges from equilibrium)
        
        Args:
            y: Point at which to evaluate stability
            
        Returns:
            Dictionary with 'eigenvalue', 'stable' (bool), 'critical' (bool)
            
        Example:
            >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
            >>> stability = model.stability_analysis(0.2)
            >>> print(f"Eigenvalue: {stability['eigenvalue']:.6f}")
            >>> print(f"Stable: {stability['stable']}")
        """
        if y < 0:
            warnings.warn(f"Negative y value: {y}. Setting to 0.")
            y = 0
            
        # Compute eigenvalue λ = -P + n*Q*y^(n-1)
        eigenvalue = -self.P + self.n * self.Q * (y ** (self.n - 1))
        
        # Determine stability
        stable = eigenvalue < 0
        critical = np.abs(eigenvalue) < 1e-6  # Near zero
        
        return {
            'eigenvalue': eigenvalue,
            'stable': stable,
            'critical': critical,
            'unstable': eigenvalue > 0
        }
    
    def stability_indicator(self, y: np.ndarray) -> np.ndarray:
        """
        Compute stability indicator λ(y) for array of y values.
        
        Args:
            y: Array of aggregated variable values
            
        Returns:
            Array of eigenvalues λ(y) = -P + n*Q*y^(n-1)
        """
        y = np.maximum(y, 0)  # Ensure non-negative
        return -self.P + self.n * self.Q * (y ** (self.n - 1))
    
    def bifurcation_distance(self, y: float) -> float:
        """
        Compute distance to bifurcation point (loss of stability).
        
        Bifurcation occurs when λ(y) = 0, which gives:
            y_bifurcation = (P / (n*Q))^(1/(n-1))
        
        Args:
            y: Current value of aggregated variable
            
        Returns:
            Distance to bifurcation (positive means stable, negative means unstable)
            
        Example:
            >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
            >>> dist = model.bifurcation_distance(0.2)
            >>> print(f"Distance to bifurcation: {dist:.6f}")
        """
        y_bifurcation = (self.P / (self.n * self.Q)) ** (1.0 / (self.n - 1))
        return y_bifurcation - y
    
    def phase_portrait_data(
        self,
        y_min: float = 0.0,
        y_max: float = 1.0,
        n_points: int = 100
    ) -> Dict[str, np.ndarray]:
        """
        Generate data for phase portrait (y, dy/dt).
        
        Args:
            y_min: Minimum y value
            y_max: Maximum y value
            n_points: Number of points to evaluate
            
        Returns:
            Dictionary with 'y' and 'dydt' arrays
            
        Example:
            >>> model = LagrangeModel(P=0.1, Q=0.01, n=2.5)
            >>> phase = model.phase_portrait_data(y_min=0, y_max=1, n_points=100)
        """
        y = np.linspace(y_min, y_max, n_points)
        dydt = self.derivative_array(y)
        
        return {
            'y': y,
            'dydt': dydt
        }
    
    def critical_threshold(self) -> float:
        """
        Compute critical threshold where system becomes unstable.
        
        Returns λ(y) = 0:
            y_critical = (P / (n*Q))^(1/(n-1))
        
        Returns:
            Critical y value
        """
        return (self.P / (self.n * self.Q)) ** (1.0 / (self.n - 1))
    
    def __repr__(self) -> str:
        """String representation of the model."""
        return f"LagrangeModel(P={self.P:.6f}, Q={self.Q:.6f}, n={self.n:.6f})"
    
    def get_parameters(self) -> Dict[str, float]:
        """
        Get model parameters as dictionary.
        
        Returns:
            Dictionary with 'P', 'Q', 'n' keys
        """
        return {
            'P': self.P,
            'Q': self.Q,
            'n': self.n
        }
