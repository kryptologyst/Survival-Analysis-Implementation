"""
Evaluation metrics for survival analysis.
"""
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import roc_auc_score, average_precision_score
from lifelines.utils import concordance_index
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
import seaborn as sns


class SurvivalMetrics:
    """
    Comprehensive survival analysis evaluation metrics.
    """
    
    def __init__(self, time_points: List[float] = None):
        """
        Initialize survival metrics calculator.
        
        Args:
            time_points: Time points for time-dependent metrics
        """
        self.time_points = time_points or [30, 90, 180, 365, 730]
        
    def concordance_index(
        self, 
        durations: Union[np.ndarray, torch.Tensor], 
        predictions: Union[np.ndarray, torch.Tensor], 
        events: Union[np.ndarray, torch.Tensor]
    ) -> float:
        """
        Calculate concordance index (C-index).
        
        Args:
            durations: Survival times
            predictions: Risk predictions
            events: Event indicators
            
        Returns:
            Concordance index
        """
        if isinstance(durations, torch.Tensor):
            durations = durations.numpy().flatten()
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.numpy().flatten()
        if isinstance(events, torch.Tensor):
            events = events.numpy().flatten()
            
        return concordance_index(durations, -predictions, events)
    
    def integrated_brier_score(
        self,
        durations: Union[np.ndarray, torch.Tensor],
        events: Union[np.ndarray, torch.Tensor],
        survival_predictions: Union[np.ndarray, torch.Tensor],
        time_points: Optional[List[float]] = None
    ) -> float:
        """
        Calculate Integrated Brier Score (IBS).
        
        Args:
            durations: Survival times
            events: Event indicators
            survival_predictions: Predicted survival probabilities
            time_points: Time points for evaluation
            
        Returns:
            Integrated Brier Score
        """
        if time_points is None:
            time_points = self.time_points
            
        if isinstance(durations, torch.Tensor):
            durations = durations.numpy().flatten()
        if isinstance(events, torch.Tensor):
            events = events.numpy().flatten()
        if isinstance(survival_predictions, torch.Tensor):
            survival_predictions = survival_predictions.numpy()
            
        # Calculate Brier score at each time point
        brier_scores = []
        
        for t in time_points:
            # Create binary outcomes at time t
            y_true = (durations <= t) & (events == 1)
            y_pred = 1 - survival_predictions[:, np.argmin(np.abs(np.array(time_points) - t))]
            
            # Calculate Brier score
            brier_score = np.mean((y_true - y_pred) ** 2)
            brier_scores.append(brier_score)
            
        # Integrate over time
        return np.trapz(brier_scores, time_points) / (max(time_points) - min(time_points))
    
    def time_dependent_auc(
        self,
        durations: Union[np.ndarray, torch.Tensor],
        events: Union[np.ndarray, torch.Tensor],
        risk_scores: Union[np.ndarray, torch.Tensor],
        time_points: Optional[List[float]] = None
    ) -> Dict[float, float]:
        """
        Calculate time-dependent AUC.
        
        Args:
            durations: Survival times
            events: Event indicators
            risk_scores: Risk predictions
            time_points: Time points for evaluation
            
        Returns:
            Dictionary of time points and corresponding AUC values
        """
        if time_points is None:
            time_points = self.time_points
            
        if isinstance(durations, torch.Tensor):
            durations = durations.numpy().flatten()
        if isinstance(events, torch.Tensor):
            events = events.numpy().flatten()
        if isinstance(risk_scores, torch.Tensor):
            risk_scores = risk_scores.numpy().flatten()
            
        auc_scores = {}
        
        for t in time_points:
            # Create binary outcomes at time t
            y_true = (durations <= t) & (events == 1)
            
            # Only consider patients at risk at time t
            at_risk = durations >= t
            
            if np.sum(y_true[at_risk]) > 0 and np.sum(~y_true[at_risk]) > 0:
                try:
                    auc = roc_auc_score(y_true[at_risk], risk_scores[at_risk])
                    auc_scores[t] = auc
                except ValueError:
                    auc_scores[t] = 0.5
            else:
                auc_scores[t] = 0.5
                
        return auc_scores
    
    def calibration_slope_intercept(
        self,
        durations: Union[np.ndarray, torch.Tensor],
        events: Union[np.ndarray, torch.Tensor],
        predictions: Union[np.ndarray, torch.Tensor],
        time_point: float
    ) -> Tuple[float, float]:
        """
        Calculate calibration slope and intercept.
        
        Args:
            durations: Survival times
            events: Event indicators
            predictions: Risk predictions
            time_point: Time point for evaluation
            
        Returns:
            Tuple of (slope, intercept)
        """
        if isinstance(durations, torch.Tensor):
            durations = durations.numpy().flatten()
        if isinstance(events, torch.Tensor):
            events = events.numpy().flatten()
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.numpy().flatten()
            
        # Create binary outcomes at time point
        y_true = (durations <= time_point) & (events == 1)
        
        # Fit logistic regression
        from sklearn.linear_model import LogisticRegression
        
        if np.sum(y_true) > 0 and np.sum(~y_true) > 0:
            lr = LogisticRegression()
            lr.fit(predictions.reshape(-1, 1), y_true)
            slope = lr.coef_[0][0]
            intercept = lr.intercept_[0]
        else:
            slope, intercept = 1.0, 0.0
            
        return slope, intercept
    
    def evaluate_model(
        self,
        durations: Union[np.ndarray, torch.Tensor],
        events: Union[np.ndarray, torch.Tensor],
        risk_predictions: Union[np.ndarray, torch.Tensor],
        survival_predictions: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> Dict[str, Union[float, Dict]]:
        """
        Comprehensive model evaluation.
        
        Args:
            durations: Survival times
            events: Event indicators
            risk_predictions: Risk score predictions
            survival_predictions: Survival probability predictions
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}
        
        # C-index
        metrics['c_index'] = self.concordance_index(durations, risk_predictions, events)
        
        # Time-dependent AUC
        metrics['time_dependent_auc'] = self.time_dependent_auc(
            durations, events, risk_predictions
        )
        
        # Calibration at median time
        median_time = np.median(durations[events == 1])
        slope, intercept = self.calibration_slope_intercept(
            durations, events, risk_predictions, median_time
        )
        metrics['calibration_slope'] = slope
        metrics['calibration_intercept'] = intercept
        
        # Integrated Brier Score (if survival predictions provided)
        if survival_predictions is not None:
            metrics['integrated_brier_score'] = self.integrated_brier_score(
                durations, events, survival_predictions
            )
            
        return metrics


def plot_survival_curves(
    durations: np.ndarray,
    events: np.ndarray,
    groups: Optional[np.ndarray] = None,
    title: str = "Survival Curves",
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot Kaplan-Meier survival curves.
    
    Args:
        durations: Survival times
        events: Event indicators
        groups: Group labels for stratification
        title: Plot title
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if groups is None:
        # Single curve
        kmf = KaplanMeierFitter()
        kmf.fit(durations, events)
        kmf.plot_survival_function(ax=ax, label='Overall')
    else:
        # Multiple curves by group
        unique_groups = np.unique(groups)
        for group in unique_groups:
            mask = groups == group
            kmf = KaplanMeierFitter()
            kmf.fit(durations[mask], events[mask])
            kmf.plot_survival_function(ax=ax, label=f'Group {group}')
    
    ax.set_title(title)
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Survival Probability')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig


def plot_calibration_curve(
    durations: np.ndarray,
    events: np.ndarray,
    predictions: np.ndarray,
    time_point: float,
    n_bins: int = 10,
    title: str = "Calibration Plot",
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Plot calibration curve.
    
    Args:
        durations: Survival times
        events: Event indicators
        predictions: Risk predictions
        time_point: Time point for evaluation
        n_bins: Number of bins for calibration
        title: Plot title
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create binary outcomes at time point
    y_true = (durations <= time_point) & (events == 1)
    
    # Bin predictions
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    observed_freq = []
    predicted_freq = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (predictions > bin_lower) & (predictions <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            observed_freq.append(y_true[in_bin].mean())
            predicted_freq.append(predictions[in_bin].mean())
    
    # Plot calibration curve
    ax.plot(predicted_freq, observed_freq, 'o-', label='Model')
    ax.plot([0, 1], [0, 1], '--', label='Perfect Calibration')
    
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('Observed Frequency')
    ax.set_title(f'{title} (t={time_point} days)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig


def create_evaluation_report(
    metrics: Dict[str, Union[float, Dict]],
    model_name: str = "Model"
) -> str:
    """
    Create a formatted evaluation report.
    
    Args:
        metrics: Evaluation metrics dictionary
        model_name: Name of the model
        
    Returns:
        Formatted report string
    """
    report = f"\n{'='*50}\n"
    report += f"EVALUATION REPORT: {model_name}\n"
    report += f"{'='*50}\n\n"
    
    # C-index
    if 'c_index' in metrics:
        report += f"C-index: {metrics['c_index']:.4f}\n"
    
    # Calibration
    if 'calibration_slope' in metrics:
        report += f"Calibration Slope: {metrics['calibration_slope']:.4f}\n"
    if 'calibration_intercept' in metrics:
        report += f"Calibration Intercept: {metrics['calibration_intercept']:.4f}\n"
    
    # IBS
    if 'integrated_brier_score' in metrics:
        report += f"Integrated Brier Score: {metrics['integrated_brier_score']:.4f}\n"
    
    # Time-dependent AUC
    if 'time_dependent_auc' in metrics:
        report += "\nTime-dependent AUC:\n"
        for time_point, auc in metrics['time_dependent_auc'].items():
            report += f"  t={time_point:3.0f} days: {auc:.4f}\n"
    
    report += f"\n{'='*50}\n"
    
    return report
