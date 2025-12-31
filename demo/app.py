"""
Streamlit demo for survival analysis.
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.dataset import SyntheticSurvivalDataset
from src.models.survival_models import CoxProportionalHazards, DeepSurvModel
from src.metrics.evaluation import SurvivalMetrics, plot_survival_curves, plot_calibration_curve
from src.utils.device import set_seed


# Page configuration
st.set_page_config(
    page_title="Survival Analysis Demo",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .disclaimer {
        background-color: #ffebee;
        border: 1px solid #f44336;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
        color: #c62828;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 5px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🏥 Survival Analysis Demo</h1>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
⚠️ DISCLAIMER: This is a research demonstration tool only. 
NOT FOR CLINICAL USE. NOT FOR MEDICAL DIAGNOSIS OR TREATMENT DECISIONS.
Always consult qualified healthcare professionals for medical advice.
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model Type",
    ["Cox Proportional Hazards", "DeepSurv"],
    index=0
)

# Data parameters
st.sidebar.subheader("Data Parameters")
n_samples = st.sidebar.slider("Number of Samples", 100, 2000, 1000)
random_seed = st.sidebar.number_input("Random Seed", value=42, min_value=1, max_value=1000)

# Model parameters
st.sidebar.subheader("Model Parameters")
if model_type == "DeepSurv":
    hidden_dim = st.sidebar.slider("Hidden Dimension", 32, 128, 64)
    num_layers = st.sidebar.slider("Number of Layers", 1, 4, 2)
    dropout = st.sidebar.slider("Dropout Rate", 0.0, 0.5, 0.1)
    learning_rate = st.sidebar.selectbox("Learning Rate", [1e-4, 1e-3, 1e-2], index=1)
    num_epochs = st.sidebar.slider("Number of Epochs", 10, 200, 50)

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🤖 Model Training", "📈 Results", "🔍 Explainability"])

with tab1:
    st.header("Data Overview")
    
    # Generate synthetic data
    with st.spinner("Generating synthetic survival dataset..."):
        set_seed(random_seed)
        dataset_generator = SyntheticSurvivalDataset(n_samples=n_samples, random_seed=random_seed)
        data = dataset_generator.generate_dataset()
    
    # Data summary
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", f"{len(data):,}")
    
    with col2:
        event_rate = data['event'].mean()
        st.metric("Event Rate", f"{event_rate:.1%}")
    
    with col3:
        median_survival = data[data['event'] == 1]['survival_time'].median()
        st.metric("Median Survival (days)", f"{median_survival:.0f}")
    
    with col4:
        mean_age = data['age'].mean()
        st.metric("Mean Age", f"{mean_age:.1f}")
    
    # Data visualization
    st.subheader("Data Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Survival time distribution
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(data['survival_time'], bins=30, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Survival Time (days)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Survival Times')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        # Event distribution
        fig, ax = plt.subplots(figsize=(8, 6))
        event_counts = data['event'].value_counts()
        ax.pie(event_counts.values, labels=['Censored', 'Event'], autopct='%1.1f%%', startangle=90)
        ax.set_title('Event Distribution')
        st.pyplot(fig)
    
    # Feature correlation
    st.subheader("Feature Correlations")
    feature_cols = [col for col in data.columns if col not in ['survival_time', 'event']]
    corr_matrix = data[feature_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
    ax.set_title('Feature Correlation Matrix')
    st.pyplot(fig)
    
    # Show sample data
    st.subheader("Sample Data")
    st.dataframe(data.head(10))

with tab2:
    st.header("Model Training")
    
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model..."):
            # Prepare data
            feature_cols = [col for col in data.columns if col not in ['survival_time', 'event']]
            
            # Convert to numpy arrays
            X = data[feature_cols].values
            durations = data['survival_time'].values
            events = data['event'].values
            
            # Train model
            if model_type == "Cox Proportional Hazards":
                model = CoxProportionalHazards()
                model.fit(
                    torch.FloatTensor(X),
                    torch.FloatTensor(durations),
                    torch.FloatTensor(events)
                )
                
                # Predictions
                predictions = model.predict_partial_hazard(torch.FloatTensor(X))
                predictions = predictions.numpy()
                
            elif model_type == "DeepSurv":
                # Simple training loop for demo
                model = DeepSurvModel(
                    input_dim=len(feature_cols),
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    dropout=dropout
                )
                
                # Convert to tensors
                X_tensor = torch.FloatTensor(X)
                durations_tensor = torch.FloatTensor(durations)
                events_tensor = torch.FloatTensor(events)
                
                # Simple training
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
                criterion = torch.nn.MSELoss()
                
                progress_bar = st.progress(0)
                for epoch in range(num_epochs):
                    optimizer.zero_grad()
                    outputs = model(X_tensor)
                    loss = criterion(outputs, events_tensor)
                    loss.backward()
                    optimizer.step()
                    
                    progress_bar.progress((epoch + 1) / num_epochs)
                
                predictions = model(X_tensor).detach().numpy()
            
            # Calculate metrics
            metrics_calculator = SurvivalMetrics()
            metrics = metrics_calculator.evaluate_model(durations, events, predictions)
            
            # Store results in session state
            st.session_state.model = model
            st.session_state.predictions = predictions
            st.session_state.metrics = metrics
            st.session_state.data = data
            st.session_state.feature_cols = feature_cols
            
        st.success("Model training completed!")

with tab3:
    st.header("Results")
    
    if 'metrics' in st.session_state:
        metrics = st.session_state.metrics
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("C-index", f"{metrics['c_index']:.4f}")
        
        with col2:
            st.metric("Calibration Slope", f"{metrics['calibration_slope']:.4f}")
        
        with col3:
            st.metric("Calibration Intercept", f"{metrics['calibration_intercept']:.4f}")
        
        with col4:
            if 'integrated_brier_score' in metrics:
                st.metric("Integrated Brier Score", f"{metrics['integrated_brier_score']:.4f}")
        
        # Time-dependent AUC
        st.subheader("Time-dependent AUC")
        time_auc = metrics['time_dependent_auc']
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(time_auc.keys()),
            y=list(time_auc.values()),
            mode='lines+markers',
            name='AUC',
            line=dict(color='blue', width=3)
        ))
        fig.add_hline(y=0.5, line_dash="dash", line_color="red", 
                     annotation_text="Random Performance")
        
        fig.update_layout(
            title="Time-dependent AUC",
            xaxis_title="Time (days)",
            yaxis_title="AUC",
            yaxis=dict(range=[0.4, 1.0])
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Survival curves
        st.subheader("Survival Curves")
        
        # Create risk groups
        predictions = st.session_state.predictions
        data = st.session_state.data
        
        # Split into risk groups
        risk_quartiles = np.percentile(predictions, [25, 50, 75])
        data['risk_group'] = pd.cut(predictions, 
                                   bins=[-np.inf, risk_quartiles[0], risk_quartiles[1], 
                                        risk_quartiles[2], np.inf],
                                   labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
        
        # Plot survival curves
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for group in ['Low', 'Medium-Low', 'Medium-High', 'High']:
            group_data = data[data['risk_group'] == group]
            if len(group_data) > 0:
                from lifelines import KaplanMeierFitter
                kmf = KaplanMeierFitter()
                kmf.fit(group_data['survival_time'], group_data['event'])
                kmf.plot_survival_function(ax=ax, label=f'{group} Risk (n={len(group_data)})')
        
        ax.set_title('Kaplan-Meier Survival Curves by Risk Group')
        ax.set_xlabel('Time (days)')
        ax.set_ylabel('Survival Probability')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        
        # Calibration plot
        st.subheader("Calibration Plot")
        median_time = data[data['event'] == 1]['survival_time'].median()
        
        fig = plot_calibration_curve(
            data['survival_time'].values,
            data['event'].values,
            predictions,
            median_time,
            title=f"Calibration at {median_time:.0f} days"
        )
        
        st.pyplot(fig)
        
    else:
        st.info("Please train a model first to see results.")

with tab4:
    st.header("Explainability")
    
    if 'model' in st.session_state and 'feature_cols' in st.session_state:
        st.subheader("Feature Importance")
        
        # Simple feature importance for Cox model
        if model_type == "Cox Proportional Hazards":
            try:
                coef_df = pd.DataFrame({
                    'Feature': st.session_state.feature_cols,
                    'Coefficient': st.session_state.model.model.params_.values,
                    'P-value': st.session_state.model.model.summary['p'].values
                })
                
                # Sort by absolute coefficient
                coef_df['abs_coef'] = abs(coef_df['Coefficient'])
                coef_df = coef_df.sort_values('abs_coef', ascending=True)
                
                # Plot
                fig, ax = plt.subplots(figsize=(10, 8))
                bars = ax.barh(coef_df['Feature'], coef_df['Coefficient'])
                
                # Color bars by significance
                for i, (bar, p_val) in enumerate(zip(bars, coef_df['P-value'])):
                    if p_val < 0.05:
                        bar.set_color('red')
                    elif p_val < 0.1:
                        bar.set_color('orange')
                    else:
                        bar.set_color('blue')
                
                ax.set_xlabel('Coefficient')
                ax.set_title('Cox Model Coefficients (Red: p<0.05, Orange: p<0.1, Blue: p≥0.1)')
                ax.grid(True, alpha=0.3)
                
                st.pyplot(fig)
                
                # Show table
                st.subheader("Coefficient Table")
                st.dataframe(coef_df[['Feature', 'Coefficient', 'P-value']].round(4))
                
            except Exception as e:
                st.error(f"Error displaying feature importance: {str(e)}")
        
        # SHAP-like explanation for neural networks
        elif model_type == "DeepSurv":
            st.info("Feature importance analysis for DeepSurv models requires additional implementation.")
            
            # Show feature statistics
            st.subheader("Feature Statistics")
            feature_stats = data[st.session_state.feature_cols].describe()
            st.dataframe(feature_stats)
    
    else:
        st.info("Please train a model first to see explainability results.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    <p>Survival Analysis Demo - Research Tool Only</p>
    <p>NOT FOR CLINICAL USE | NOT FOR MEDICAL DIAGNOSIS</p>
</div>
""", unsafe_allow_html=True)
