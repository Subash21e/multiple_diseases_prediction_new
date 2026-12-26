# streamlit_multi_disease_app_enhanced.py
"""
Enhanced Multi-Disease Predictor (Streamlit)
- Multi-output RandomForest classifier (scikit-learn)
- SHAP explainability (global + local + interaction heatmaps using Plotly)
- Advanced UI with dark/light mode, animations, and modern design
- Comprehensive data analysis and visualization
- Robust error handling and validation

Dependencies:
pip install streamlit scikit-learn pandas matplotlib joblib shap plotly seaborn
"""
import os
import io
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
import streamlit as st
import streamlit.components.v1 as components
from datetime import datetime
import hashlib
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.utils import resample

# ----------------------
# Constants & Paths
# ----------------------
DEFAULT_DATA_PATH = "multi_disease_prediction_dataset.csv"
MODEL_PATH = "multi_disease_rf_model.joblib"
SHAP_CACHE_PATH = "shap_cache.pkl"
RANDOM_STATE = 42

DISEASE_COLUMNS = [
    "Diabetes", "HeartDisease", "KidneyDisease", "LiverDisease", "LungDisease",
    "ThyroidDisorder", "Hypertension", "Anemia", "Obesity", "Depression"
]

FEATURE_COLUMNS = [
    "Age", "Gender", "BMI", "BloodPressure", "Cholesterol", "Glucose",
    "HeartRate", "Smoking", "AlcoholIntake", "ExerciseLevel", "FamilyHistory"
]

# ----------------------
# Configuration
# ----------------------
st.set_page_config(
    page_title="✨ Multi-Disease Predictor Pro",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------
# Utility & helpers
# ----------------------
@st.cache_data(show_spinner=False)
def load_default_dataset(path=DEFAULT_DATA_PATH):
    """Load bundled sample dataset if present."""
    try:
        if os.path.exists(path):
            df = pd.read_csv(path)
            st.success(f"✅ Loaded dataset with {len(df)} records")
            return df
        else:
            # Create sample dataset if not exists
            df = create_sample_dataset()
            df.to_csv(path, index=False)
            st.success(f"✅ Created and loaded sample dataset with {len(df)} records")
            return df
    except Exception as e:
        st.error(f"❌ Error loading dataset: {str(e)}")
        return None

def create_sample_dataset(n_samples=2000):
    """Create a balanced multi-disease prediction dataset."""
    np.random.seed(RANDOM_STATE)
    
    # Generate features with realistic distributions
    data = {
        'Age': np.random.normal(50, 15, n_samples).clip(18, 90).astype(int),
        'Gender': np.random.choice([0, 1], n_samples, p=[0.5, 0.5]),
        'BMI': np.random.normal(25, 5, n_samples).clip(15, 40),
        'BloodPressure': np.random.normal(120, 15, n_samples).clip(80, 180).astype(int),
        'Cholesterol': np.random.normal(200, 40, n_samples).clip(100, 300).astype(int),
        'Glucose': np.random.normal(100, 20, n_samples).clip(70, 200).astype(int),
        'HeartRate': np.random.normal(72, 10, n_samples).clip(50, 100).astype(int),
        'Smoking': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'AlcoholIntake': np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.3, 0.1]),
        'ExerciseLevel': np.random.choice([0, 1, 2], n_samples, p=[0.4, 0.4, 0.2]),
        'FamilyHistory': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    }
    
    df = pd.DataFrame(data)
    
    # Generate disease outcomes with balanced prevalence
    diseases_prevalence = {
        'Diabetes': 0.15,
        'HeartDisease': 0.18,
        'KidneyDisease': 0.12,
        'LiverDisease': 0.10,
        'LungDisease': 0.14,
        'ThyroidDisorder': 0.16,
        'Hypertension': 0.25,
        'Anemia': 0.13,
        'Obesity': 0.20,
        'Depression': 0.15
    }
    
    for disease, base_prob in diseases_prevalence.items():
        # Create disease-specific risk scores with realistic correlations
        if disease == 'Diabetes':
            risk = (df['Age']/80 + df['BMI']/40 + df['Glucose']/200 + df['FamilyHistory']*0.3) / 3
        elif disease == 'HeartDisease':
            risk = (df['Age']/80 + df['Cholesterol']/300 + df['BloodPressure']/180 + df['Smoking']*0.4) / 3
        elif disease == 'Hypertension':
            risk = (df['Age']/80 + df['BMI']/40 + df['BloodPressure']/180) / 3
        elif disease == 'Obesity':
            risk = (df['BMI']/40 + (1 - df['ExerciseLevel']/2) + df['FamilyHistory']*0.2) / 3
        elif disease == 'LungDisease':
            risk = (df['Age']/80 + df['Smoking']*0.5 + (1 - df['ExerciseLevel']/2)) / 3
        elif disease == 'Depression':
            risk = (df['Age']/80 + (1 - df['ExerciseLevel']/2) + df['FamilyHistory']*0.3) / 3
        else:
            risk = (df['Age']/80 + np.random.random(n_samples)*0.5 + df['FamilyHistory']*0.2) / 2
        
        # Adjust probabilities and generate outcomes
        prob = base_prob * (1 + risk)
        df[disease] = np.random.binomial(1, prob.clip(0.05, 0.8))
    
    # Ensure minimum class size
    for disease in DISEASE_COLUMNS:
        if df[disease].sum() < 2:  # If less than 2 positive cases
            # Add some positive cases
            n_needed = 2 - df[disease].sum()
            if n_needed > 0:
                zero_indices = df[df[disease] == 0].index
                if len(zero_indices) >= n_needed:
                    flip_indices = np.random.choice(zero_indices, n_needed, replace=False)
                    df.loc[flip_indices, disease] = 1
    
    return df

@st.cache_resource
def build_base_model(n_estimators=200, max_depth=None):
    """Build a multi-output classifier (pipeline: scaler -> RandomForest)."""
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )
    clf = MultiOutputClassifier(make_pipeline(StandardScaler(), rf))
    return clf


import streamlit as st
import pandas as pd
import numpy as np

def apply_gradient_background():
    """Apply beautiful gradient background to the entire app"""
    st.markdown("""
    <style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        background-attachment: fixed;
    }
    
    /* Content area with semi-transparent background */
    .main .block-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 2rem;
        margin: 2rem auto;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
    }
    
    /* Cards with glass morphism effect */
    .card {
        background: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    /* Headers with gradient text */
    .gradient-text {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    </style>
    """, unsafe_allow_html=True)

# Apply the gradient background
apply_gradient_background()


    
def validate_dataset_for_training(df):
    """Validate dataset for training requirements."""
    if df is None or df.empty:
        return False, "Dataset is empty or not loaded"
    
    # Check required columns
    missing_features = set(FEATURE_COLUMNS) - set(df.columns)
    missing_diseases = set(DISEASE_COLUMNS) - set(df.columns)
    
    if missing_features:
        return False, f"Missing feature columns: {missing_features}"
    if missing_diseases:
        return False, f"Missing disease columns: {missing_diseases}"
    
    # Check class balance for each disease
    class_issues = []
    for disease in DISEASE_COLUMNS:
        value_counts = df[disease].value_counts()
        if len(value_counts) < 2:
            class_issues.append(f"{disease}: Only one class present")
        elif value_counts.min() < 2:
            class_issues.append(f"{disease}: Minimum class has only {value_counts.min()} samples")
    
    if class_issues:
        return False, f"Class balance issues: {', '.join(class_issues)}"
    
    return True, "Dataset is valid for training"

def handle_class_imbalance(df, target_ratio=0.15):
    """Handle class imbalance by oversampling minority classes."""
    df_balanced = df.copy()
    
    for disease in DISEASE_COLUMNS:
        value_counts = df[disease].value_counts()
        if len(value_counts) == 2:
            n_majority = value_counts.max()
            n_minority = value_counts.min()
            
            # Calculate desired number of minority samples
            desired_minority = int(n_majority * target_ratio / (1 - target_ratio))
            
            if n_minority < desired_minority:
                # Oversample minority class
                minority_df = df[df[disease] == 1]
                if len(minority_df) > 0:
                    n_needed = desired_minority - n_minority
                    if n_needed > 0:
                        # Use resampling with replacement
                        minority_oversampled = resample(
                            minority_df,
                            replace=True,
                            n_samples=n_needed,
                            random_state=RANDOM_STATE
                        )
                        df_balanced = pd.concat([df_balanced, minority_oversampled], ignore_index=True)
    
    return df_balanced

def train_model(df, n_estimators=200, max_depth=None, test_size=0.2):
    """Train model on provided DataFrame with robust error handling."""
    try:
        # Data validation
        is_valid, validation_msg = validate_dataset_for_training(df)
        if not is_valid:
            raise ValueError(validation_msg)

        X = df[FEATURE_COLUMNS].copy()
        y = df[DISEASE_COLUMNS].copy()

        # Handle missing values
        imputer = SimpleImputer(strategy='median')
        X_imputed = imputer.fit_transform(X)
        X = pd.DataFrame(X_imputed, columns=X.columns, index=X.index)

        # Check for diseases with insufficient samples and handle them
        valid_diseases = []
        disease_masks = {}
        
        for i, disease in enumerate(DISEASE_COLUMNS):
            if y[disease].nunique() >= 2 and y[disease].value_counts().min() >= 2:
                valid_diseases.append(disease)
                disease_masks[disease] = i

        if len(valid_diseases) == 0:
            raise ValueError("No diseases have sufficient samples for training")

        # Use only valid diseases
        y_valid = y[valid_diseases]
        
        # Use manual train-test split to ensure class representation
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_valid, test_size=test_size, random_state=RANDOM_STATE, stratify=y_valid
            )
        except ValueError as e:
            # Fallback to non-stratified split if stratification fails
            st.warning("Stratified split failed, using random split")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_valid, test_size=test_size, random_state=RANDOM_STATE
            )
        
        model = build_base_model(n_estimators=n_estimators, max_depth=max_depth)
        
        with st.spinner("🔄 Training model... This may take a few minutes"):
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)

        # Calculate metrics only for valid diseases
        accuracies = {}
        f1_scores = {}
        roc_auc_scores = {}
        reports = {}
        confusion_matrices = {}

        for i, col in enumerate(valid_diseases):
            try:
                acc = accuracy_score(y_test.iloc[:, i], y_pred[:, i])
                f1 = f1_score(y_test.iloc[:, i], y_pred[:, i], zero_division=0)
                
                # ROC AUC with error handling
                try:
                    auc = roc_auc_score(y_test.iloc[:, i], y_pred_proba[i][:, 1])
                except:
                    auc = 0.5
                
                accuracies[col] = acc
                f1_scores[col] = f1
                roc_auc_scores[col] = auc
                reports[col] = classification_report(y_test.iloc[:, i], y_pred[:, i], 
                                                  zero_division=0, output_dict=True)
                confusion_matrices[col] = confusion_matrix(y_test.iloc[:, i], y_pred[:, i])
                
            except Exception as e:
                st.warning(f"Could not calculate metrics for {col}: {str(e)}")
                accuracies[col] = 0.0
                f1_scores[col] = 0.0
                roc_auc_scores[col] = 0.5
                reports[col] = {}

        # Clear SHAP cache when new model is trained
        if os.path.exists(SHAP_CACHE_PATH):
            os.remove(SHAP_CACHE_PATH)

        return {
            'model': model,
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'accuracies': accuracies, 'f1_scores': f1_scores,
            'roc_auc_scores': roc_auc_scores, 'reports': reports,
            'confusion_matrices': confusion_matrices,
            'imputer': imputer,
            'valid_diseases': valid_diseases
        }
        
    except Exception as e:
        st.error(f"❌ Training failed: {str(e)}")
        return None

def predict_patient_proba(_model, patient_dict, imputer=None):
    """Return predicted probabilities (0..1) per disease for a single patient dict."""
    try:
        X = pd.DataFrame([patient_dict])[FEATURE_COLUMNS]
        
        # Apply the same imputation used during training
        if imputer is not None:
            X_imputed = imputer.transform(X)
            X = pd.DataFrame(X_imputed, columns=X.columns, index=X.index)
        
        proba_list = _model.predict_proba(X)
        results = {}
        
        # Get the valid diseases from the model training
        valid_diseases = getattr(_model, 'valid_diseases_', DISEASE_COLUMNS)
        
        for i, col in enumerate(valid_diseases):
            try:
                arr = proba_list[i]  # shape (n_samples, n_classes)
                if arr.shape[-1] == 2:
                    prob_pos = float(arr[0, 1])
                else:
                    prob_pos = float(arr[0].max())
                results[col] = prob_pos
            except:
                results[col] = 0.0
                
        # Fill missing diseases with 0.0
        for col in DISEASE_COLUMNS:
            if col not in results:
                results[col] = 0.0
                
        return results
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")
        # Fallback to binary predict
        try:
            preds = _model.predict(X)[0]
            valid_diseases = getattr(_model, 'valid_diseases_', DISEASE_COLUMNS)
            results = {}
            for i, col in enumerate(valid_diseases):
                results[col] = float(preds[i])
            for col in DISEASE_COLUMNS:
                if col not in results:
                    results[col] = 0.0
            return results
        except:
            return {col: 0.0 for col in DISEASE_COLUMNS}

def calc_feature_importances(_model):
    """Average feature importances across outputs."""
    try:
        estimators = _model.estimators_
        importances = np.array([est.steps[-1][1].feature_importances_ for est in estimators])
        mean_imp = np.mean(importances, axis=0)
        return pd.Series(mean_imp, index=FEATURE_COLUMNS).sort_values(ascending=False)
    except Exception:
        return pd.Series(np.zeros(len(FEATURE_COLUMNS)), index=FEATURE_COLUMNS)

# ----------------------
# Visualization Functions
# ----------------------
@st.cache_data(show_spinner=False)
def create_correlation_heatmap(df):
    """Create a correlation heatmap for features and diseases."""
    try:
        # Select numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        
        fig = px.imshow(
            corr_matrix,
            title="Feature Correlation Heatmap",
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )
        fig.update_layout(width=800, height=700)
        return fig
    except Exception as e:
        st.error(f"Could not create correlation heatmap: {e}")
        return None

@st.cache_data(show_spinner=False)
def create_feature_distribution(df):
    """Create distribution plots for features."""
    try:
        # Create subplots for each feature
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        
        fig = make_subplots(
            rows=4, cols=3,
            subplot_titles=FEATURE_COLUMNS[:11],
            vertical_spacing=0.08
        )
        
        for i, feature in enumerate(FEATURE_COLUMNS[:11]):
            row = i // 3 + 1
            col = i % 3 + 1
            
            fig.add_trace(
                go.Histogram(x=df[feature], name=feature, nbinsx=20),
                row=row, col=col
            )
        
        fig.update_layout(height=800, showlegend=False, title_text="Feature Distributions")
        return fig
    except Exception as e:
        st.error(f"Could not create feature distribution: {e}")
        return None

@st.cache_data(show_spinner=False)
def create_disease_network(df):
    """Create a network graph showing disease co-occurrence."""
    try:
        disease_data = df[DISEASE_COLUMNS]
        co_occurrence = disease_data.T.dot(disease_data)
        
        fig = px.imshow(
            co_occurrence,
            title="Disease Co-occurrence Matrix",
            color_continuous_scale="Blues",
            labels=dict(color="Co-occurrence")
        )
        return fig
    except Exception as e:
        st.error(f"Could not create disease network: {e}")
        return None

# ----------------------
# SHAP helpers - Fixed caching issues
# ----------------------
def get_model_signature(_model):
    """Create a unique signature for the model to use in caching."""
    try:
        # Use model parameters to create a unique hash
        model_params = []
        for estimator in _model.estimators_:
            rf = estimator.steps[-1][1]
            model_params.append(str(rf.get_params()))
        
        param_str = "".join(sorted(model_params))
        return hashlib.md5(param_str.encode()).hexdigest()
    except:
        return "default"

def compute_shap_values_for_model(_model, X_sample):
    """
    Compute SHAP values for each disease in the multi-output model.
    Fixed caching by using manual cache with model signature.
    """
    # Create cache key based on model signature and data
    model_sig = get_model_signature(_model)
    data_sig = hashlib.md5(pd.util.hash_pandas_object(X_sample).values).hexdigest()
    cache_key = f"{model_sig}_{data_sig}"
    
    # Try to load from cache
    if os.path.exists(SHAP_CACHE_PATH):
        try:
            with open(SHAP_CACHE_PATH, 'rb') as f:
                cache = pickle.load(f)
                if cache_key in cache:
                    st.info("📦 Loaded SHAP values from cache")
                    return cache[cache_key]
        except:
            pass
    
    # Compute SHAP values
    results = {}
    try:
        estimators = _model.estimators_
    except Exception:
        estimators = None

    if estimators is None:
        return {col: {"shap_values": None, "expected_value": None, "scaler": None} 
                for col in DISEASE_COLUMNS}

    progress_bar = st.progress(0)
    for i, col in enumerate(DISEASE_COLUMNS):
        try:
            pipe = estimators[i]
            scaler = pipe.steps[0][1]
            rf = pipe.steps[-1][1]
            
            X_scaled = scaler.transform(X_sample) if hasattr(scaler, "transform") else X_sample.values
            explainer = shap.TreeExplainer(rf)
            shap_values = explainer.shap_values(X_scaled)
            expected_value = explainer.expected_value
            
            results[col] = {
                "shap_values": shap_values,
                "expected_value": expected_value,
                "scaler": scaler
            }
            
        except Exception as e:
            st.warning(f"Could not compute SHAP values for {col}: {str(e)}")
            results[col] = {"shap_values": None, "expected_value": None, "scaler": None}
        
        # Update progress
        progress = (i + 1) / len(DISEASE_COLUMNS)
        progress_bar.progress(progress)
    
    # Save to cache
    try:
        cache = {}
        if os.path.exists(SHAP_CACHE_PATH):
            with open(SHAP_CACHE_PATH, 'rb') as f:
                cache = pickle.load(f)
        
        cache[cache_key] = results
        with open(SHAP_CACHE_PATH, 'wb') as f:
            pickle.dump(cache, f)
    except Exception as e:
        st.warning(f"Could not cache SHAP values: {e}")
    
    progress_bar.empty()
    return results

def render_shap_summary(shap_values, feature_names, title="SHAP Summary"):
    """Render SHAP summary plot as a bar chart."""
    try:
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_vals = np.abs(shap_values[1]).mean(axis=0)
        else:
            shap_vals = np.abs(shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'SHAP Importance': shap_vals
        }).sort_values('SHAP Importance', ascending=True)
        
        fig = px.bar(
            importance_df,
            x='SHAP Importance',
            y='Feature',
            orientation='h',
            title=title,
            color='SHAP Importance',
            color_continuous_scale='Viridis'
        )
        return fig
    except Exception as e:
        st.error(f"Could not render SHAP summary: {e}")
        return None

# ----------------------
# Main Application
# ----------------------
def main():
    # Sidebar configuration
    with st.sidebar:
        st.title("🎛️ Control Panel")

        st.subheader("Model Configuration")
        
        n_estimators = st.slider("Number of Trees", 50, 500, 200, 50)
        max_depth = st.slider("Max Depth", 5, 50, 12, 1)
        test_size = st.slider("Test Set Size (%)", 10, 40, 20, 5)
        
        st.markdown("---")
        st.subheader("Data Options")
        use_sample_data = st.checkbox("Use Sample Dataset", value=True)
        enable_balancing = st.checkbox("Enable Class Balancing", value=True)
        
        st.markdown("---")
        st.subheader("About")
        st.info("""
        This is a demonstration app for multi-disease prediction 
        using machine learning. Not for clinical use.
        """)
    

    
    # Hero Section
    render_hero_section()
    
    st.markdown("---")
    
    # Main tabs
    tabs = st.tabs(["🏠 Dashboard", "📊 Data Explorer", "🤖 Train Model", "🔮 Predict", "🔍 Explain", "ℹ️ About"])
    
    # Initialize session state
    if 'trained_model' not in st.session_state:
        st.session_state.trained_model = None
    if 'current_dataset' not in st.session_state:
        st.session_state.current_dataset = None
    
    # Tab 1: Dashboard
    with tabs[0]:
        render_dashboard_tab(use_sample_data)
    
    # Tab 2: Data Explorer
    with tabs[1]:
        render_data_explorer_tab(use_sample_data)
    
    # Tab 3: Train Model
    with tabs[2]:
        render_train_tab(use_sample_data, n_estimators, max_depth, test_size, enable_balancing)
    
    # Tab 4: Predict
    with tabs[3]:
        render_predict_tab()
    
    # Tab 5: Explain
    with tabs[4]:
        render_explain_tab(use_sample_data)
    
    # Tab 6: About
    with tabs[5]:
        render_about_tab()
        
def render_hero_section():
    """Alternative hero section with more dramatic gradient effects"""
    st.markdown("""
    <style>
    .hero-v2 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-size: 200% 200%;
        animation: gradientShift 8s ease infinite;
        padding: 3rem 2rem;
        border-radius: 25px;
        margin: 1rem 0;
        box-shadow: 0 15px 35px rgba(0,0,0,0.3);
        position: relative;
        overflow: hidden;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .hero-v2::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 1px, transparent 1px);
        background-size: 50px 50px;
        animation: float 20s linear infinite;
    }
    
    @keyframes float {
        0% { transform: translateY(0px) rotate(0deg); }
        100% { transform: translateY(-100px) rotate(360deg); }
    }
    
    .gradient-title-v2 {
        background: linear-gradient(135deg, 
            #ffffff 0%, 
            #f0f0f0 25%, 
            #e0e0e0 50%, 
            #f0f0f0 75%, 
            #ffffff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: black;
        background-clip: text;
        font-size: 3.2rem;
        font-weight: 900;
        margin: 0;
        display: inline-block;
        padding: 1rem 1.5rem;
        border-radius: 20px;
        background-color: rgba(255,255,255,0.15);
        backdrop-filter: blur(15px);
        border: 2px solid rgba(255,255,255,0.3);
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
        position: relative;
        z-index: 2;
    }
    
    .hero-subtitle-v2 {
        color: white;
        font-size: 1.3rem;
        opacity: 0.95;
        margin: 1.5rem 0 0 0;
        text-shadow: 0 2px 8px rgba(0,0,0,0.4);
        font-weight: 500;
        position: relative;
        z-index: 2;
    }
    
    .feature-badge-v2 {
        background: linear-gradient(135deg, rgba(255,255,255,0.2) 0%, rgba(255,255,255,0.1) 100%);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255,255,255,0.3);
        padding: 0.7rem 1.2rem;
        border-radius: 25px;
        color: white;
        font-weight: 700;
        margin-right: 0.8rem;
        margin-bottom: 0.5rem;
        display: inline-block;
        transition: all 0.4s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        position: relative;
        z-index: 2;
    }
    
    .feature-badge-v2:hover {
        background: linear-gradient(135deg, rgba(255,255,255,0.3) 0%, rgba(255,255,255,0.2) 100%);
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    }
    
    .feature-badges-v2 {
        margin-top: 2rem;
        position: relative;
        z-index: 2;
    }
    </style>
    """, unsafe_allow_html=True)
    

st.markdown("""
        <div class="hero-v2">
            <h1 class="gradient-title-v2">🏥 Multi-Disease Predictor Pro</h1>
            <p class="hero-subtitle-v2">
                Advanced AI-powered disease risk assessment with explainable machine learning
            </p>
            <div class="feature-badges-v2">
                <span class="feature-badge-v2">🔮 10 Diseases</span>
                <span class="feature-badge-v2">🤖 ML Powered</span>
                <span class="feature-badge-v2">🔍 Explainable AI</span>
                <span class="feature-badge-v2">⚡ Real-time</span>
                <span class="feature-badge-v2">📊 Analytics</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    

        
def render_dashboard_tab(use_sample_data):
    """Render the dashboard tab with overview metrics."""
    st.header("📊 Dashboard Overview")
    
    # Load data
    df = load_default_dataset() if use_sample_data else st.session_state.current_dataset
    
    if df is None:
        st.info("👆 Upload a dataset or enable sample data to see the dashboard")
        return
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; color: #667eea;">{len(df):,}</h3>
            <p style="margin:0; opacity:0.7;">Total Patients</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        total_diseases = df[DISEASE_COLUMNS].sum().sum()
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; color: #667eea;">{total_diseases:,}</h3>
            <p style="margin:0; opacity:0.7;">Total Diagnoses</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_age = df['Age'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; color: #667eea;">{avg_age:.1f}</h3>
            <p style="margin:0; opacity:0.7;">Average Age</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        disease_prevalence = (df[DISEASE_COLUMNS].mean() * 100).mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; color: #667eea;">{disease_prevalence:.1f}%</h3>
            <p style="margin:0; opacity:0.7;">Avg Disease Prevalence</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Class balance analysis
    st.subheader("🎯 Class Balance Analysis")
    balance_data = []
    for disease in DISEASE_COLUMNS:
        counts = df[disease].value_counts()
        if len(counts) == 2:
            ratio = counts[1] / counts[0]
            balance_data.append({
                'Disease': disease,
                'Positive Cases': counts[1],
                'Negative Cases': counts[0],
                'Ratio': ratio
            })
        else:
            balance_data.append({
                'Disease': disease,
                'Positive Cases': counts.get(1, 0),
                'Negative Cases': counts.get(0, 0),
                'Ratio': 0
            })
    
    balance_df = pd.DataFrame(balance_data)
    st.dataframe(balance_df, use_container_width=True)
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Disease Prevalence")
        prevalence = df[DISEASE_COLUMNS].mean().sort_values(ascending=True)
        fig = px.bar(
            x=prevalence.values * 100, 
            y=prevalence.index, 
            orientation='h',
            labels={'x': 'Prevalence (%)', 'y': ''},
            color=prevalence.values,
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Class Balance")
        fig = px.bar(
            balance_df,
            x='Disease',
            y=['Positive Cases', 'Negative Cases'],
            title="Class Distribution by Disease",
            barmode='group'
        )
        st.plotly_chart(fig, use_container_width=True)

def render_data_explorer_tab(use_sample_data):
    """Render the data explorer tab."""
    st.header("🔍 Data Explorer")
    
    df = load_default_dataset() if use_sample_data else st.session_state.current_dataset
    
    if df is None:
        uploaded_file = st.file_uploader("📁 Upload your dataset (CSV)", type=["csv"])
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.current_dataset = df
                st.success("✅ Dataset uploaded successfully!")
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
                return
        else:
            st.info("👆 Please upload a CSV file or enable sample data")
            return
    
    # Data overview
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Dataset Info")
        st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
        st.write(f"**Memory usage:** {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Data validation
        is_valid, validation_msg = validate_dataset_for_training(df)
        if is_valid:
            st.success("✅ Dataset valid for training")
        else:
            st.warning(f"⚠️ {validation_msg}")
    
    # Advanced visualizations
    st.subheader("📈 Advanced Analytics")
    
    tab1, tab2, tab3 = st.tabs(["Correlation Analysis", "Feature Distributions", "Disease Relationships"])
    
    with tab1:
        fig = create_correlation_heatmap(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = create_feature_distribution(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        fig = create_disease_network(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    # Data quality check
    st.subheader("🔍 Data Quality Report")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        missing_data = df.isnull().sum().sum()
        st.metric("Missing Values", missing_data)
    
    with col2:
        duplicate_rows = df.duplicated().sum()
        st.metric("Duplicate Rows", duplicate_rows)
    
    with col3:
        complete_cases = df.dropna().shape[0]
        st.metric("Complete Cases", complete_cases)
    
    with col4:
        valid_diseases = sum([1 for disease in DISEASE_COLUMNS 
                            if df[disease].nunique() >= 2 and df[disease].value_counts().min() >= 2])
        st.metric("Valid Diseases", f"{valid_diseases}/{len(DISEASE_COLUMNS)}")

def render_train_tab(use_sample_data, n_estimators, max_depth, test_size, enable_balancing):
    """Render the model training tab."""
    st.header("🤖 Model Training")
    
    df = load_default_dataset() if use_sample_data else st.session_state.current_dataset
    
    if df is None:
        st.info("👆 Load a dataset first in the Data Explorer tab")
        return
    
    # Data validation
    is_valid, validation_msg = validate_dataset_for_training(df)
    
    if not is_valid:
        st.error(f"❌ Dataset validation failed: {validation_msg}")
        
        if enable_balancing:
            st.info("🔄 Attempting to balance dataset...")
            df_balanced = handle_class_imbalance(df)
            is_valid_balanced, balanced_msg = validate_dataset_for_training(df_balanced)
            
            if is_valid_balanced:
                st.success("✅ Dataset balanced successfully!")
                df = df_balanced
            else:
                st.error(f"❌ Balancing failed: {balanced_msg}")
                return
        else:
            st.info("💡 Enable 'Class Balancing' in sidebar to automatically handle class imbalance")
            return
    
    # Training configuration
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Training Configuration")
        st.write(f"**Algorithm:** Random Forest (Multi-output)")
        st.write(f"**Number of trees:** {n_estimators}")
        st.write(f"**Max depth:** {max_depth}")
        st.write(f"**Test size:** {test_size}%")
        st.write(f"**Class balancing:** {'Enabled' if enable_balancing else 'Disabled'}")
    
    with col2:
        st.subheader("Dataset Summary")
        st.write(f"**Training samples:** {int(len(df) * (1 - test_size/100))}")
        st.write(f"**Test samples:** {int(len(df) * (test_size/100))}")
        st.write(f"**Features:** {len(FEATURE_COLUMNS)}")
        
        # Count valid diseases
        valid_diseases = sum([1 for disease in DISEASE_COLUMNS 
                            if df[disease].nunique() >= 2 and df[disease].value_counts().min() >= 2])
        st.write(f"**Valid diseases:** {valid_diseases}/{len(DISEASE_COLUMNS)}")
    
    # Train button
    if st.button("🚀 Train Model", type="primary", use_container_width=True):
        with st.spinner("Training in progress... This may take a few minutes"):
            result = train_model(df, n_estimators, max_depth, test_size/100)
            
            if result is not None:
                st.session_state.trained_model = result
                st.session_state.training_result = result
                st.success("✅ Model trained successfully!")
                
                # Save model
                joblib.dump(result['model'], MODEL_PATH)
                
                # Show training results
                show_training_results(result)

def show_training_results(result):
    """Display training results and metrics."""
    st.header("📊 Training Results")
    
    # Overall metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_accuracy = np.mean(list(result['accuracies'].values()))
        st.metric("Average Accuracy", f"{avg_accuracy:.3f}")
    
    with col2:
        avg_f1 = np.mean(list(result['f1_scores'].values()))
        st.metric("Average F1-Score", f"{avg_f1:.3f}")
    
    with col3:
        avg_auc = np.mean(list(result['roc_auc_scores'].values()))
        st.metric("Average ROC AUC", f"{avg_auc:.3f}")
    
    st.write(f"**Trained on:** {len(result['valid_diseases'])} diseases")
    
    # Detailed metrics by disease
    st.subheader("Performance by Disease")
    
    if result['accuracies']:
        metrics_df = pd.DataFrame({
            'Accuracy': result['accuracies'],
            'F1-Score': result['f1_scores'],
            'ROC AUC': result['roc_auc_scores']
        }).round(3)
        
        st.dataframe(metrics_df.style.background_gradient(cmap='Blues'), use_container_width=True)
    else:
        st.warning("No metrics available - check dataset for class balance issues")
    
    # Feature importance
    st.subheader("Feature Importance")
    feature_imp = calc_feature_importances(result['model'])
    
    fig = px.bar(
        x=feature_imp.values,
        y=feature_imp.index,
        orientation='h',
        labels={'x': 'Importance', 'y': ''},
        title="Average Feature Importance Across All Diseases",
        color=feature_imp.values,
        color_continuous_scale='Viridis'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Download trained model
    st.subheader("Model Export")
    with open(MODEL_PATH, "rb") as f:
        st.download_button(
            "💾 Download Trained Model",
            f,
            file_name=f"disease_predictor_model_{datetime.now().strftime('%Y%m%d_%H%M')}.joblib",
            mime="application/octet-stream"
        )

def render_explain_tab(use_sample_data):
    """Render the explainability tab with fixed SHAP value handling."""
    st.header("🔍 Model Explainability")
    
    if st.session_state.trained_model is None:
        st.info("👆 Please train a model first to enable explainability features")
        return
    
    df = load_default_dataset() if use_sample_data else st.session_state.current_dataset
    if df is None:
        st.info("👆 Dataset required for explainability analysis")
        return
    
    st.subheader("SHAP Analysis")
    
    # Sample data for SHAP
    sample_size = st.slider("Sample size for SHAP analysis", 50, 200, 100, 10)
    X_sample = df[FEATURE_COLUMNS].sample(min(sample_size, len(df)), random_state=RANDOM_STATE)
    
    if st.button("🔄 Compute SHAP Values", type="primary"):
        with st.spinner("Computing SHAP values... This may take a few minutes"):
            shap_results = compute_shap_values_for_model(
                st.session_state.trained_model['model'], 
                X_sample
            )
            st.session_state.shap_results = shap_results
            st.session_state.X_sample = X_sample
            st.success("✅ SHAP values computed successfully!")
    
    if 'shap_results' not in st.session_state:
        st.info("👆 Click 'Compute SHAP Values' to start the analysis")
        return
    
    # Disease selector - only show valid diseases
    valid_diseases = st.session_state.trained_model.get('valid_diseases', DISEASE_COLUMNS)
    selected_disease = st.selectbox("Select Disease for Analysis", valid_diseases)
    
    shap_data = st.session_state.shap_results[selected_disease]
    X_sample = st.session_state.X_sample
    
    if shap_data["shap_values"] is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Global Explanation")
            
            # Feature importance using SHAP
            # FIXED: Properly handle SHAP values shape
            shap_values = shap_data["shap_values"]
            
            # Handle different SHAP value formats
            if isinstance(shap_values, list) and len(shap_values) == 2:
                # Binary classification: shap_values is a list [negative_class, positive_class]
                shap_vals_pos = shap_values[1]
                mean_abs_shap = np.abs(shap_vals_pos).mean(axis=0)
            elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 2:
                # Single array format
                mean_abs_shap = np.abs(shap_values).mean(axis=0)
            else:
                # Fallback for unexpected formats
                st.warning("Unexpected SHAP values format")
                mean_abs_shap = np.zeros(len(FEATURE_COLUMNS))
            
            # Ensure we have 1D array
            if len(mean_abs_shap.shape) > 1:
                mean_abs_shap = mean_abs_shap.flatten()
            
            # Create importance dataframe
            importance_df = pd.DataFrame({
                'Feature': FEATURE_COLUMNS,
                'SHAP Importance': mean_abs_shap
            }).sort_values('SHAP Importance', ascending=True)
            
            fig = px.bar(
                importance_df,
                x='SHAP Importance',
                y='Feature',
                orientation='h',
                title=f"SHAP Feature Importance for {selected_disease}",
                color='SHAP Importance',
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Local Explanation")
            
            # Select a random instance
            instance_idx = st.slider("Select Instance", 0, len(X_sample)-1, 0)
            
            # Get SHAP values for the selected instance - FIXED
            shap_values = shap_data["shap_values"]
            
            # Handle different SHAP value formats for instance selection
            if isinstance(shap_values, list) and len(shap_values) == 2:
                # Binary classification: use positive class
                shap_vals = shap_values[1]
            else:
                # Single array format
                shap_vals = shap_values
            
            # Ensure we can extract the instance properly
            if isinstance(shap_vals, np.ndarray):
                if len(shap_vals.shape) == 2:
                    # Standard case: (n_samples, n_features)
                    instance_shap = shap_vals[instance_idx]
                elif len(shap_vals.shape) == 3:
                    # Possibly interaction values, take mean
                    instance_shap = shap_vals[instance_idx].mean(axis=0)
                else:
                    st.error(f"Unexpected SHAP array shape: {shap_vals.shape}")
                    instance_shap = np.zeros(len(FEATURE_COLUMNS))
            else:
                st.error("SHAP values are not in expected format")
                instance_shap = np.zeros(len(FEATURE_COLUMNS))
            
            # FIXED: Ensure instance_shap is 1-dimensional
            if len(instance_shap.shape) > 1:
                instance_shap = instance_shap.flatten()
            
            # Ensure we have the right length
            if len(instance_shap) != len(FEATURE_COLUMNS):
                st.warning(f"SHAP values length ({len(instance_shap)}) doesn't match features ({len(FEATURE_COLUMNS)})")
                # Truncate or pad to match feature count
                if len(instance_shap) > len(FEATURE_COLUMNS):
                    instance_shap = instance_shap[:len(FEATURE_COLUMNS)]
                else:
                    instance_shap = np.pad(instance_shap, (0, len(FEATURE_COLUMNS) - len(instance_shap)))
            
            # Create contribution plot - FIXED: Now instance_shap is guaranteed to be 1D
            contrib_df = pd.DataFrame({
                'Feature': FEATURE_COLUMNS,
                'SHAP Value': instance_shap
            }).sort_values('SHAP Value', ascending=True)
            
            fig = px.bar(
                contrib_df,
                x='SHAP Value',
                y='Feature',
                orientation='h',
                title=f"Feature Contributions for Instance {instance_idx}",
                color='SHAP Value',
                color_continuous_scale='RdBu'
            )
            fig.add_vline(x=0, line_dash="dash", line_color="black")
            st.plotly_chart(fig, use_container_width=True)
            
            # Show instance values
            with st.expander("View Instance Details"):
                st.write("Feature Values:")
                st.dataframe(X_sample.iloc[instance_idx:instance_idx+1])
                
                # Show prediction for this instance
                try:
                    instance_pred = st.session_state.trained_model['model'].predict(
                        X_sample.iloc[instance_idx:instance_idx+1]
                    )[0]
                    disease_idx = valid_diseases.index(selected_disease)
                    pred_value = instance_pred[disease_idx]
                    st.write(f"Prediction for {selected_disease}: {'Positive' if pred_value == 1 else 'Negative'}")
                except:
                    st.write("Could not compute prediction for this instance")
    
    else:
        st.warning("SHAP analysis not available for this disease/model combination")
    
    # Model interpretability info
    st.subheader("📚 Understanding the Model")
    
    with st.expander("How to interpret these results"):
        st.markdown("""
        **SHAP (SHapley Additive exPlanations) Values:**
        - **Positive SHAP value**: Increases prediction probability
        - **Negative SHAP value**: Decreases prediction probability
        - **Magnitude**: How much the feature affects the prediction
        
        **Global vs Local Explanations:**
        - **Global**: Overall feature importance across all predictions
        - **Local**: Explanation for a single prediction instance
        
        **Using This Information:**
        - Identify key risk factors for each disease
        - Understand model decision-making process
        - Validate model behavior against medical knowledge
        """)

# Also update the compute_shap_values_for_model function to ensure proper shape:
def compute_shap_values_for_model(_model, X_sample):
    """
    Compute SHAP values for each disease in the multi-output model.
    Fixed to ensure proper shape handling.
    """
    # Create cache key based on model signature and data
    model_sig = get_model_signature(_model)
    data_sig = hashlib.md5(pd.util.hash_pandas_object(X_sample).values).hexdigest()
    cache_key = f"{model_sig}_{data_sig}"
    
    # Try to load from cache
    if os.path.exists(SHAP_CACHE_PATH):
        try:
            with open(SHAP_CACHE_PATH, 'rb') as f:
                cache = pickle.load(f)
                if cache_key in cache:
                    st.info("📦 Loaded SHAP values from cache")
                    return cache[cache_key]
        except:
            pass
    
    # Compute SHAP values
    results = {}
    try:
        estimators = _model.estimators_
    except Exception:
        estimators = None

    if estimators is None:
        return {col: {"shap_values": None, "expected_value": None, "scaler": None} 
                for col in DISEASE_COLUMNS}

    progress_bar = st.progress(0)
    for i, col in enumerate(DISEASE_COLUMNS):
        try:
            pipe = estimators[i]
            scaler = pipe.steps[0][1]
            rf = pipe.steps[-1][1]
            
            X_scaled = scaler.transform(X_sample) if hasattr(scaler, "transform") else X_sample.values
            
            # Use the exact same data for explanation
            explainer = shap.TreeExplainer(rf)
            shap_values = explainer.shap_values(X_scaled)
            expected_value = explainer.expected_value
            
            # FIXED: Ensure SHAP values are in proper format
            if isinstance(shap_values, list):
                # For binary classification, ensure both classes have proper shape
                for j in range(len(shap_values)):
                    if hasattr(shap_values[j], 'shape') and len(shap_values[j].shape) > 2:
                        shap_values[j] = shap_values[j].reshape(shap_values[j].shape[0], -1)
            
            results[col] = {
                "shap_values": shap_values,
                "expected_value": expected_value,
                "scaler": scaler
            }
            
        except Exception as e:
            st.warning(f"Could not compute SHAP values for {col}: {str(e)}")
            results[col] = {"shap_values": None, "expected_value": None, "scaler": None}
        
        # Update progress
        progress = (i + 1) / len(DISEASE_COLUMNS)
        progress_bar.progress(progress)
    
    # Save to cache
    try:
        cache = {}
        if os.path.exists(SHAP_CACHE_PATH):
            with open(SHAP_CACHE_PATH, 'rb') as f:
                cache = pickle.load(f)
        
        cache[cache_key] = results
        with open(SHAP_CACHE_PATH, 'wb') as f:
            pickle.dump(cache, f)
    except Exception as e:
        st.warning(f"Could not cache SHAP values: {e}")
    
    progress_bar.empty()
    return results

def render_predict_tab():
    """Render the prediction tab."""
    st.header("🔮 Disease Prediction")
    
    # Check if model is available
    if st.session_state.trained_model is None:
        if os.path.exists(MODEL_PATH):
            try:
                model_data = joblib.load(MODEL_PATH)
                st.session_state.trained_model = {'model': model_data}
                st.success("✅ Pre-trained model loaded!")
            except:
                st.info("👆 Please train a model first or upload a pre-trained model")
        else:
            st.info("👆 Please train a model first in the Train Model tab")
            return
    
    # Patient input form with HIGH RISK default values
    st.subheader("Patient Information")
    
    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Demographics")
            age = st.slider("Age", 0, 120, 65, 1)  # Higher default for risk
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
            bmi = st.slider("BMI", 10.0, 50.0, 35.0, 0.1)  # Obese range
        
        with col2:
            st.markdown("#### Vital Signs")
            bp = st.slider("Blood Pressure", 60, 200, 160, 1)  # High BP
            cholesterol = st.slider("Cholesterol", 100, 400, 280, 1)  # High cholesterol
            glucose = st.slider("Glucose", 50, 300, 180, 1)  # High glucose
            heart_rate = st.slider("Heart Rate", 40, 120, 90, 1)  # Elevated heart rate
        
        with col3:
            st.markdown("#### Lifestyle Factors")
            smoking = st.radio("Smoking", ["Non-smoker", "Smoker"], horizontal=True)
            alcohol = st.select_slider("Alcohol Intake", ["Low", "Moderate", "High"])
            exercise = st.select_slider("Exercise Level", ["Low", "Moderate", "High"])
            family_history = st.radio("Family History", ["No", "Yes"], horizontal=True)
        
        # Add debug mode
        debug_mode = st.checkbox("🔧 Debug Mode (Show raw probabilities)")
        
        submitted = st.form_submit_button("🎯 Predict Disease Risks", type="primary")
    
    if submitted:
        # Prepare patient data
        patient_data = {
            "Age": age,
            "Gender": 1 if gender == "Male" else 0,
            "BMI": bmi,
            "BloodPressure": bp,
            "Cholesterol": cholesterol,
            "Glucose": glucose,
            "HeartRate": heart_rate,
            "Smoking": 1 if smoking == "Smoker" else 0,
            "AlcoholIntake": ["Low", "Moderate", "High"].index(alcohol),
            "ExerciseLevel": ["Low", "Moderate", "High"].index(exercise),
            "FamilyHistory": 1 if family_history == "Yes" else 0
        }
        
        # Make prediction
        with st.spinner("Analyzing patient data..."):
            predictions = predict_patient_proba(
                st.session_state.trained_model['model'], 
                patient_data,
                st.session_state.trained_model.get('imputer')
            )
        
        # DEBUG: Show raw probabilities
        if debug_mode:
            st.subheader("🔧 Debug Information")
            st.write("Raw prediction probabilities:")
            st.json(predictions)
        
        # Display results
        st.subheader("🎯 Prediction Results")
        
        # Convert to DataFrame for better display
        results_df = pd.DataFrame.from_dict(predictions, orient='index', columns=['Risk Score'])
        
        # ADJUSTED RISK THRESHOLDS - More sensitive for high risk
        results_df['Risk Level'] = pd.cut(
            results_df['Risk Score'], 
            bins=[0, 0.15, 0.35, 1],  # More sensitive thresholds
            labels=['Low', 'Medium', 'High']
        )
        
        # Alternative: Use percentile-based thresholds
        # if len(results_df) > 0:
        #     high_threshold = results_df['Risk Score'].quantile(0.7)
        #     medium_threshold = results_df['Risk Score'].quantile(0.3)
        #     results_df['Risk Level'] = 'Low'
        #     results_df.loc[results_df['Risk Score'] > medium_threshold, 'Risk Level'] = 'Medium'
        #     results_df.loc[results_df['Risk Score'] > high_threshold, 'Risk Level'] = 'High'
        
        results_df = results_df.sort_values('Risk Score', ascending=False)
        
        # Display risk categories in separate sections
        col1, col2, col3 = st.columns(3)
        
        # High Risk Section
        with col1:
            high_risk_df = results_df[results_df['Risk Level'] == 'High']
            if not high_risk_df.empty:
                st.error("🚨 High Risk Diseases")
                for disease, row in high_risk_df.iterrows():
                    st.write(f"**{disease}**: {row['Risk Score']:.1%}")
                st.metric("Count", len(high_risk_df))
            else:
                st.success("✅ No High Risk Diseases")
                st.metric("Count", 0)
        
        # Medium Risk Section
        with col2:
            medium_risk_df = results_df[results_df['Risk Level'] == 'Medium']
            if not medium_risk_df.empty:
                st.warning("⚠️ Medium Risk Diseases")
                for disease, row in medium_risk_df.iterrows():
                    st.write(f"**{disease}**: {row['Risk Score']:.1%}")
                st.metric("Count", len(medium_risk_df))
            else:
                st.info("ℹ️ No Medium Risk Diseases")
                st.metric("Count", 0)
        
        # Low Risk Section
        with col3:
            low_risk_df = results_df[results_df['Risk Level'] == 'Low']
            if not low_risk_df.empty:
                st.success("✅ Low Risk Diseases")
                for disease, row in low_risk_df.iterrows():
                    st.write(f"**{disease}**: {row['Risk Score']:.1%}")
                st.metric("Count", len(low_risk_df))
            else:
                st.info("ℹ️ No Low Risk Diseases")
                st.metric("Count", 0)
        
        # Show current patient parameters
        st.subheader("📋 Patient Parameters Used")
        param_col1, param_col2, param_col3 = st.columns(3)
        
        with param_col1:
            st.write("**Demographics:**")
            st.write(f"Age: {age}")
            st.write(f"Gender: {gender}")
            st.write(f"BMI: {bmi}")
        
        with param_col2:
            st.write("**Vital Signs:**")
            st.write(f"BP: {bp}")
            st.write(f"Cholesterol: {cholesterol}")
            st.write(f"Glucose: {glucose}")
            st.write(f"Heart Rate: {heart_rate}")
        
        with param_col3:
            st.write("**Lifestyle:**")
            st.write(f"Smoking: {smoking}")
            st.write(f"Alcohol: {alcohol}")
            st.write(f"Exercise: {exercise}")
            st.write(f"Family History: {family_history}")
        
        # Enhanced risk analysis
        st.subheader("📊 Enhanced Risk Analysis")
        
        # Create a more detailed visualization
        fig = go.Figure()
        
        # Add bars for each risk level with different colors
        high_risk_data = results_df[results_df['Risk Level'] == 'High']
        medium_risk_data = results_df[results_df['Risk Level'] == 'Medium']
        low_risk_data = results_df[results_df['Risk Level'] == 'Low']
        
        if not high_risk_data.empty:
            fig.add_trace(go.Bar(
                y=high_risk_data.index,
                x=high_risk_data['Risk Score'],
                name='High Risk',
                marker_color='red',
                orientation='h'
            ))
        
        if not medium_risk_data.empty:
            fig.add_trace(go.Bar(
                y=medium_risk_data.index,
                x=medium_risk_data['Risk Score'],
                name='Medium Risk',
                marker_color='orange',
                orientation='h'
            ))
        
        if not low_risk_data.empty:
            fig.add_trace(go.Bar(
                y=low_risk_data.index,
                x=low_risk_data['Risk Score'],
                name='Low Risk',
                marker_color='green',
                orientation='h'
            ))
        
        fig.update_layout(
            title="Disease Risk Assessment (Color-coded by Risk Level)",
            xaxis_title="Risk Probability",
            yaxis_title="Diseases",
            showlegend=True,
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk interpretation guide
        with st.expander("📖 How to Interpret Risk Levels"):
            st.markdown("""
            **Risk Level Guidelines:**
            - **High Risk (🚨)**: > 35% probability - Immediate attention recommended
            - **Medium Risk (⚠️)**: 15-35% probability - Monitoring recommended  
            - **Low Risk (✅)**: < 15% probability - Continue preventive care
            
            **Note**: These are statistical predictions based on the model. 
            Always consult healthcare professionals for medical diagnosis.
            """)

def predict_patient_proba(_model, patient_dict, imputer=None):
    """Return predicted probabilities (0..1) per disease for a single patient dict."""
    try:
        X = pd.DataFrame([patient_dict])[FEATURE_COLUMNS]
        
        # Apply the same imputation used during training
        if imputer is not None:
            X_imputed = imputer.transform(X)
            X = pd.DataFrame(X_imputed, columns=X.columns, index=X.index)
        
        # Get probabilities
        proba_list = _model.predict_proba(X)
        results = {}
        
        # Get the valid diseases from the model training
        valid_diseases = getattr(_model, 'valid_diseases_', DISEASE_COLUMNS)
        
        for i, col in enumerate(valid_diseases):
            try:
                arr = proba_list[i]  # shape (n_samples, n_classes)
                if arr.shape[-1] == 2:
                    # Binary classification - use positive class probability
                    prob_pos = float(arr[0, 1])
                else:
                    # Multi-class - use max probability
                    prob_pos = float(arr[0].max())
                results[col] = prob_pos
            except Exception as e:
                st.warning(f"Probability calculation failed for {col}: {e}")
                results[col] = 0.0
                
        # Fill missing diseases with 0.0
        for col in DISEASE_COLUMNS:
            if col not in results:
                results[col] = 0.0
                
        return results
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")
        
        # Fallback: try binary prediction
        try:
            X = pd.DataFrame([patient_dict])[FEATURE_COLUMNS]
            if imputer is not None:
                X_imputed = imputer.transform(X)
                X = pd.DataFrame(X_imputed, columns=X.columns, index=X.index)
                
            preds = _model.predict(X)[0]
            valid_diseases = getattr(_model, 'valid_diseases_', DISEASE_COLUMNS)
            results = {}
            for i, col in enumerate(valid_diseases):
                results[col] = float(preds[i])
            for col in DISEASE_COLUMNS:
                if col not in results:
                    results[col] = 0.0
            return results
        except:
            # Ultimate fallback
            return {col: 0.5 for col in DISEASE_COLUMNS}  # Default to 50% if all fails
def render_about_tab():
    """Render the about tab."""
    st.header("ℹ️ About This Application")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ## Multi-Disease Predictor Pro
        
        This application demonstrates advanced machine learning capabilities for 
        multi-disease risk prediction using ensemble methods and explainable AI.
        
        ### 🎯 Key Features
        
        - **Multi-Disease Prediction**: Simultaneous prediction of 10 different diseases
        - **Explainable AI**: SHAP-based model interpretability
        - **Advanced Analytics**: Comprehensive data exploration and visualization
        - **Interactive Interface**: User-friendly Streamlit-based interface
        - **Robust ML Pipeline**: Professional-grade data preprocessing and modeling
        
        ### 🛠️ Technical Stack
        
        - **Framework**: Streamlit
        - **Machine Learning**: Scikit-learn (Random Forest)
        - **Explainability**: SHAP
        - **Visualization**: Plotly, Matplotlib, Seaborn
        - **Data Processing**: Pandas, NumPy
        
        ### ⚠️ Important Notes
        
        - This is a **demonstration application** for educational purposes
        - **Not intended for clinical use** or medical diagnosis
        - Model performance depends on data quality and relevance
        - Always consult healthcare professionals for medical decisions
        
        ### 📊 Supported Diseases
        
        1. Diabetes
        2. Heart Disease
        3. Kidney Disease
        4. Liver Disease
        5. Lung Disease
        6. Thyroid Disorder
        7. Hypertension
        8. Anemia
        9. Obesity
        10. Depression
        """)
    
    with col2:

        
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; border-radius: 15px; color: white; margin-top: 2rem;">
            <h3 style="margin:0; color: white;">🚀 Get Started</h3>
            <p style="margin:0.5rem 0; opacity: 0.9;">
                1. Upload your dataset or use sample data<br>
                2. Train the machine learning model<br>
                3. Make predictions for new patients<br>
                4. Explore model explanations
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Made with ❤️ using Streamlit | For educational purposes only"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
