"""
SEIR (Susceptible-Exposed-Infected-Recovered) epidemiological model.
"""

from typing import Tuple
import numpy as np
from scipy.integrate import odeint
from .base_model import BaseModel


class SEIRModel(BaseModel):
    """
    SEIR compartmental model.
    
    Susceptible -> Exposed -> Infected -> Recovered
    
    Parameters
    ----------
    population : int
        Total population size
    initial_infected : int
        Initial number of infected individuals
    beta : float
        Transmission rate
    sigma : float
        Incubation rate (1/incubation period)
    gamma : float
        Recovery rate (1/infectious period)
    """
    
    def __init__(self, population: int, initial_infected: int = 1,
                 beta: float = 0.5, sigma: float = 0.2, gamma: float = 0.1):
        """Initialize SEIR model."""
        super().__init__(population, initial_infected)
        self.beta = beta
        self.sigma = sigma  # Incubation rate
        self.gamma = gamma
        self.validate_parameters()
    
    def _derivatives(self, state: np.ndarray, t: float) -> np.ndarray:
        """
        Calculate derivatives for SEIR model.
        
        dS/dt = -β * S * I / N
        dE/dt = β * S * I / N - σ * E
        dI/dt = σ * E - γ * I
        dR/dt = γ * I
        """
        S, E, I, R = state
        N = self.population
        
        dS_dt = -self.beta * S * I / N
        dE_dt = self.beta * S * I / N - self.sigma * E
        dI_dt = self.sigma * E - self.gamma * I
        dR_dt = self.gamma * I
        
        return np.array([dS_dt, dE_dt, dI_dt, dR_dt])
    
    def simulate(self, days: int, dt: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Run SEIR simulation.
        
        Parameters
        ----------
        days : int
            Number of days to simulate
        dt : float
            Time step (not used with odeint, for API consistency)
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Time array, S, E, I, R arrays
        """
        # Initial conditions
        S0 = self.population - self.initial_infected
        E0 = 0
        I0 = self.initial_infected
        R0 = 0
        
        state0 = [S0, E0, I0, R0]
        
        # Time vector
        t = np.linspace(0, days, int(days / dt))
        
        # Solve ODE
        solution = odeint(self._derivatives, state0, t)
        
        S = solution[:, 0]
        E = solution[:, 1]
        I = solution[:, 2]
        R = solution[:, 3]
        
        return t, S, E, I, R
    
    def validate_parameters(self) -> bool:
        """Validate SEIR-specific parameters."""
        super().validate_parameters()
        
        if self.beta <= 0:
            raise ValueError("Beta (transmission rate) must be positive")
        if self.sigma <= 0:
            raise ValueError("Sigma (incubation rate) must be positive")
        if self.gamma <= 0:
            raise ValueError("Gamma (recovery rate) must be positive")
        
        return True
    
    def get_basic_reproduction_number(self) -> float:
        """Calculate basic reproduction number (R0)."""
        
        R0 = β / γ
        
        Returns
        -------
        float
            Basic reproduction number
        """
        return self.beta / self.gamma
    
    def get_incubation_period(self) -> float:
        """Get average incubation period."""
        
        Returns
        -------
        float
            Incubation period in days
        """
        return 1.0 / self.sigma
    
    def get_infectious_period(self) -> float:
        """Get average infectious period."""
        
        Returns
        -------
        float
            Infectious period in days
        """
        return 1.0 / self.gamma
    
    def get_peak_infections(self, days: int) -> Tuple[float, int]:
        """Find peak infection time and number."""
        
        Parameters
        ----------
        days : int
            Number of days to simulate
            
        Returns
        -------
        Tuple[float, int]
            Time of peak infections (days), number of infections
        """
        t, S, E, I, R = self.simulate(days)
        peak_idx = np.argmax(I)
        return t[peak_idx], int(I[peak_idx])
