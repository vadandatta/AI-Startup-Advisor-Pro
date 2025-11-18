import numpy as np
import pandas as pd
import joblib
import json
from tensorflow.keras.models import load_model
import plotly.graph_objects as go

class StartupSHAPExplainer:
    def __init__(self, model_path, preprocessor_path, metadata_path):
        self.model = load_model(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.feature_names = self.preprocessor.get_feature_names_out()
        self.explainer = None
        
    def create_explainer(self, background_data=None, n_background=100):
        """Create SHAP explainer with background data"""
        try:
            import shap
        except ImportError:
            print("SHAP not installed. Please install with: pip install shap")
            return None
            
        if background_data is None:
            # Use training data or create synthetic background
            background_data = self._create_background_data(n_background)
        
        # Create SHAP explainer for TensorFlow model
        self.explainer = shap.Explainer(self.model, background_data)
        
    def _create_background_data(self, n_samples=100):
        """Create background data for SHAP explanation"""
        # Create synthetic background data that covers the feature space
        background_data = []
        
        for feature in self.feature_names:
            if 'num__' in feature:
                # Numeric features - use normal distribution
                background_data.append(np.random.normal(0, 1, n_samples))
            else:
                # Categorical features - use binary distribution
                background_data.append(np.random.choice([0, 1], n_samples))
        
        return np.array(background_data).T
    
    def explain_prediction(self, input_data):
        """Generate SHAP explanation for a single prediction"""
        try:
            import shap
        except ImportError:
            print("SHAP not installed. Please install with: pip install shap")
            return None
            
        if self.explainer is None:
            self.create_explainer()
        
        if self.explainer is None:
            return None
            
        # Calculate SHAP values
        shap_values = self.explainer(input_data.reshape(1, -1))
        
        return shap_values
    
    def get_feature_importance(self, shap_values):
        """Extract feature importance from SHAP values"""
        if shap_values is None:
            return {}
            
        feature_importance = {}
        for i, feature in enumerate(self.feature_names):
            # Clean feature names
            clean_name = self._clean_feature_name(feature)
            feature_importance[clean_name] = float(np.abs(shap_values.values[0, i]))
        
        return dict(sorted(feature_importance.items(), 
                         key=lambda x: x[1], reverse=True))
    
    def _clean_feature_name(self, feature_name):
        """Clean feature names for display"""
        # Remove transformer prefixes
        if feature_name.startswith('num__'):
            return feature_name.replace('num__', '')
        elif feature_name.startswith('cat__'):
            # Handle categorical features
            clean_name = feature_name.replace('cat__', '')
            # Extract the actual category value
            if '_' in clean_name:
                base_feature, value = clean_name.split('_', 1)
                return f"{base_feature}: {value}"
            return clean_name
        return feature_name
    
    def get_base_value(self, shap_values):
        """Extract base value from SHAP values, handling different formats"""
        if shap_values is None:
            return 0.5  # Default baseline
            
        try:
            # Handle different SHAP value formats
            if hasattr(shap_values, 'base_values'):
                base_val = shap_values.base_values
                # Convert to scalar if it's an array
                if isinstance(base_val, (np.ndarray, list)):
                    return float(base_val[0]) if len(base_val) > 0 else 0.5
                else:
                    return float(base_val)
            else:
                return 0.5  # Fallback baseline
        except:
            return 0.5  # Fallback baseline
    
    def create_shap_waterfall_plot(self, shap_values, max_features=10):
        """Create waterfall plot for SHAP values with proper base value handling"""
        if shap_values is None:
            # Return empty plot if SHAP values are not available
            fig = go.Figure()
            fig.update_layout(
                title="SHAP Analysis Not Available",
                xaxis_title="Install SHAP to enable this feature",
                height=400
            )
            return fig
            
        # Get base value
        base_value = self.get_base_value(shap_values)
        
        # Get feature names and values
        feature_names = [self._clean_feature_name(f) for f in self.feature_names]
        shap_vals = shap_values.values[0]
        
        # Sort by absolute SHAP value
        indices = np.argsort(np.abs(shap_vals))[::-1][:max_features]
        sorted_features = [feature_names[i] for i in indices]
        sorted_values = [shap_vals[i] for i in indices]
        
        # Calculate cumulative values for waterfall
        cumulative_values = [base_value]
        for val in sorted_values:
            cumulative_values.append(cumulative_values[-1] + val)
        
        # Create waterfall plot
        fig = go.Figure(go.Waterfall(
            name="Prediction Impact",
            orientation="h",
            y=sorted_features,
            x=sorted_values,
            base=base_value,
            measure=["relative"] * len(sorted_features),
            decreasing={"marker": {"color": "#dc2626"}},
            increasing={"marker": {"color": "#059669"}},
            connector={"line": {"color": "rgb(63, 63, 63)"}},
        ))
        
        # Add final value annotation
        final_value = cumulative_values[-1]
        fig.add_annotation(
            x=final_value,
            y=len(sorted_features) - 0.5,
            text=f"Final: {final_value:.3f}",
            showarrow=True,
            arrowhead=2,
            ax=50,
            ay=0
        )
        
        fig.update_layout(
            title="SHAP Feature Impact Analysis",
            xaxis_title="Impact on Prediction Score",
            yaxis_title="Features",
            height=500,
            showlegend=False,
            font=dict(color="#1e293b"),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        
        return fig
    
    def create_shap_summary_plot(self, shap_values, max_features=15):
        """Create a summary bar plot of SHAP values as fallback"""
        if shap_values is None:
            fig = go.Figure()
            fig.update_layout(title="SHAP not available")
            return fig
            
        # Get feature importance
        feature_importance = self.get_feature_importance(shap_values)
        
        # Take top features
        top_features = list(feature_importance.keys())[:max_features]
        top_importance = list(feature_importance.values())[:max_features]
        
        # Get actual SHAP values for coloring
        colors = []
        for feature in top_features:
            for i, orig_feature in enumerate(self.feature_names):
                if self._clean_feature_name(orig_feature) == feature:
                    shap_val = shap_values.values[0, i]
                    colors.append('#059669' if shap_val > 0 else '#dc2626')
                    break
        
        fig = go.Figure(go.Bar(
            x=top_importance,
            y=top_features,
            orientation='h',
            marker_color=colors
        ))
        
        fig.update_layout(
            title="Feature Impact Summary",
            xaxis_title="Absolute SHAP Value (Impact Magnitude)",
            yaxis_title="Features",
            height=500,
            showlegend=False,
            font=dict(color="#1e293b"),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        
        return fig
    
    def get_prediction_breakdown(self, shap_values):
        """Get detailed prediction breakdown"""
        if shap_values is None:
            return {
                'base_value': 0.5,
                'features': []
            }
            
        base_value = self.get_base_value(shap_values)
            
        breakdown = {
            'base_value': base_value,
            'features': []
        }
        
        for i, feature in enumerate(self.feature_names):
            clean_name = self._clean_feature_name(feature)
            shap_value = shap_values.values[0, i]
            
            breakdown['features'].append({
                'feature': clean_name,
                'shap_value': float(shap_value),
                'impact': 'Positive' if shap_value > 0 else 'Negative',
                'contribution': float(shap_value),
                'abs_impact': abs(float(shap_value))
            })
        
        # Sort by absolute impact
        breakdown['features'] = sorted(breakdown['features'], 
                                     key=lambda x: x['abs_impact'], 
                                     reverse=True)
        
        return breakdown