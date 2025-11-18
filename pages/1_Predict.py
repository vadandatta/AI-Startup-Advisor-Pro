import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from tensorflow.keras.models import load_model
import plotly.graph_objects as go
import plotly.express as px
import sys
import os

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils.visualizations import create_enhanced_gauge_chart, create_success_breakdown
from utils.shap_explainer import StartupSHAPExplainer
from utils.ai_advisor import get_ai_advisor

# Page config
st.set_page_config(
    page_title="Startup Prediction - AI Startup Advisor",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    """Load model and preprocessing artifacts with error handling"""
    try:
        model = load_model("model/startup_model.h5")
        preprocessor = joblib.load("model/preprocessor.joblib")
        
        with open("model/metadata.json", "r") as f:
            metadata = json.load(f)
        
        # Ensure required keys exist
        if 'states' not in metadata:
            metadata['states'] = ['CA', 'NY', 'MA', 'TX', 'Other']
        if 'categories' not in metadata:
            metadata['categories'] = ['software', 'web', 'mobile', 'enterprise', 'other']
            
        return model, preprocessor, metadata
        
    except FileNotFoundError as e:
        st.error(f"Model files not found: {e}")
        st.info("Please run the training script first: `python train_model.py`")
        return None, None, None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

def get_risk_level(probability):
    """Determine risk level based on probability"""
    if probability >= 0.8:
        return "Very Low Risk", "success", "Excellent! High chance of success"
    elif probability >= 0.7:
        return "Low Risk", "success", "Strong potential for success"
    elif probability >= 0.6:
        return "Moderate-Low Risk", "warning", "Good potential with some room for improvement"
    elif probability >= 0.5:
        return "Moderate Risk", "warning", "Balanced chance - focus on key areas"
    elif probability >= 0.4:
        return "Moderate-High Risk", "warning", "Needs strategic improvements"
    elif probability >= 0.3:
        return "High Risk", "error", "Significant improvements needed"
    else:
        return "Very High Risk", "error", "Major changes recommended"

def main():
    st.title("Startup Success Predictor")
    st.markdown("Enter your startup details below to get an AI-powered success prediction with detailed explanations.")
    
    model, preprocessor, metadata = load_artifacts()
    
    if model is None:
        st.error("Model not loaded. Please check if the model files exist in the 'model' folder.")
        st.info("To set up the model:")
        st.code("python train_model.py")
        return
    
    show_prediction_form(metadata, model, preprocessor)

def show_prediction_form(options, model, preprocessor):
    """Show the prediction form with the given options"""
    
    # Input form
    with st.container():
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Funding Information")
            funding_total_usd = st.number_input(
                "Total Funding (USD)",
                min_value=0,
                value=1500000,
                step=10000,
                help="Total amount of funding raised in USD"
            )
            
            funding_rounds = st.slider(
                "Number of Funding Rounds",
                min_value=0,
                max_value=10,
                value=3,
                help="Total number of funding rounds completed"
            )
            
            avg_participants = st.slider(
                "Average Investors per Round",
                min_value=1.0,
                max_value=10.0,
                value=4.0,
                step=0.5,
                help="Average number of investors participating in each round"
            )
            
            st.subheader("Investor Profile")
            has_angel = st.selectbox(
                "Has Angel Investor?",
                options=[("No", 0), ("Yes", 1)],
                format_func=lambda x: x[0],
                index=1
            )[1]
            
            has_VC = st.selectbox(
                "Has Venture Capital?",
                options=[("No", 0), ("Yes", 1)],
                format_func=lambda x: x[0],
                index=1
            )[1]
            
            is_top500 = st.selectbox(
                "Top 500 Startup?",
                options=[("No", 0), ("Yes", 1)],
                format_func=lambda x: x[0]
            )[1]
        
        with col2:
            st.subheader("Growth Metrics")
            relationships = st.slider(
                "Strategic Relationships",
                min_value=0,
                max_value=50,
                value=8,
                help="Number of key business relationships and partnerships"
            )
            
            milestones = st.slider(
                "Milestones Achieved",
                min_value=0,
                max_value=20,
                value=5,
                help="Number of significant business milestones reached"
            )
            
            st.subheader("Company Details")
            state_code = st.selectbox(
                "Headquarters State",
                options=options['states'],
                help="State where your startup is headquartered"
            )
            
            category_code = st.selectbox(
                "Industry Category",
                options=options['categories'],
                help="Primary industry category of your startup"
            )
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button(
            "Predict Success Probability with Detailed Analysis",
            use_container_width=True,
            type="primary"
        )
    
    if predict_btn:
        with st.spinner("Analyzing your startup data and generating detailed explanations..."):
            try:
                # Prepare input
                input_dict = {
                    "avg_participants": avg_participants,
                    "funding_rounds": funding_rounds,
                    "funding_total_usd": funding_total_usd,
                    "has_angel": has_angel,
                    "has_VC": has_VC,
                    "is_top500": is_top500,
                    "relationships": relationships,
                    "state_code": state_code,
                    "category_code": category_code,
                    "milestones": milestones
                }
                
                input_df = pd.DataFrame([input_dict])
                
                # Transform and predict
                X_input = preprocessor.transform(input_df)
                probability = model.predict(X_input)[0][0]
                
                # Try to load SHAP explainer
                shap_explainer = None
                shap_values = None
                try:
                    shap_explainer = StartupSHAPExplainer(
                        "model/startup_model.h5",
                        "model/preprocessor.joblib", 
                        "model/metadata.json"
                    )
                    shap_values = shap_explainer.explain_prediction(X_input[0])
                except Exception as e:
                    st.warning(f"SHAP explanations not available: {e}")
                
                # Display results
                display_prediction_results(probability, input_dict, shap_values, shap_explainer)
                
            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.info("This might be due to mismatched feature names. Please retrain the model.")
def display_ai_strategic_advice(input_data, probability, shap_breakdown, feature_importance):
    """Display clean, concise AI-powered strategic advice"""
    st.markdown("---")
    st.subheader("🤖 AI Strategic Advisor")
    st.markdown("Personalized strategic recommendations based on your startup's unique profile.")
    
    with st.spinner("Generating AI-powered strategic advice..."):
        ai_advisor = get_ai_advisor()
        
        if not ai_advisor.is_configured():
            st.info("*Enable AI-powered insights by adding your Gemini API key to see enhanced recommendations*")
        
        advice = ai_advisor.generate_strategic_advice(
            input_data, probability, shap_breakdown, feature_importance
        )
        
        # Display the advice in a clean card format with proper colors
        st.markdown("### Strategic Assessment")
        
        # Create a nice card-like container with proper text color
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #f8fafc 0%, #ffffff 50%);
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 1.5rem;
                margin: 1rem 0;
                font-size: 0.95rem;
                line-height: 1.6;
                color: #1e293b;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
            ">
            {advice}
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Add quick action points based on the analysis
        st.markdown("Recommended Focus Areas")
        
        col1, col2, col3 = st.columns(3)
        
        # Determine focus areas based on probability and key metrics
        focus_areas = []
        
        if probability < 0.6:
            if input_data['funding_rounds'] < 3:
                focus_areas.append("Secure additional funding to strengthen your financial position")
            if input_data['relationships'] < 8:
                focus_areas.append("Build strategic partnerships to expand your network")
            if input_data['milestones'] < 5:
                focus_areas.append("Achieve key milestones to demonstrate progress")
            if input_data['has_VC'] == 1 and probability < 0.5:
                focus_areas.append("Optimize investor relations and demonstrate sustainable growth")
        else:
            if input_data['is_top500'] == 0:
                focus_areas.append("**Pursue industry recognition** to build credibility")
            focus_areas.append("**Optimize growth strategies** to scale efficiently")
            focus_areas.append("**Strengthen investor relations** for future rounds")
            focus_areas.append("**Expand market reach** through strategic initiatives")
        
        # Display focus areas in styled containers
        if focus_areas:
            with col1:
                if len(focus_areas) > 0:
                    st.markdown(
                        f"""
                        <div style="
                            background: #f0f9ff;
                            border: 1px solid #7dd3fc;
                            border-radius: 8px;
                            padding: 1rem;
                            margin: 0.5rem 0;
                            color: #1e293b;
                        ">
                         {focus_areas[0]}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            with col2:
                if len(focus_areas) > 1:
                    st.markdown(
                        f"""
                        <div style="
                            background: #f0fdf4;
                            border: 1px solid #86efac;
                            border-radius: 8px;
                            padding: 1rem;
                            margin: 0.5rem 0;
                            color: #1e293b;
                        ">
                         {focus_areas[1]}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            with col3:
                if len(focus_areas) > 2:
                    st.markdown(
                        f"""
                        <div style="
                            background: #fffbeb;
                            border: 1px solid #fcd34d;
                            border-radius: 8px;
                            padding: 1rem;
                            margin: 0.5rem 0;
                            color: #1e293b;
                        ">
                         {focus_areas[2]}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
        
        # Show additional focus areas if there are more than 3
        if len(focus_areas) > 3:
            st.markdown("#### Additional Recommendations")
            additional_col1, additional_col2 = st.columns(2)
            with additional_col1:
                for i in range(3, min(5, len(focus_areas))):
                    st.info(f" {focus_areas[i]}")
        
        # Configuration hint
        if not ai_advisor.is_configured():
            with st.expander("🔧 Enable Enhanced AI Insights"):
                st.markdown("""
                **Get smarter recommendations with Gemini AI:**
                
                1. **Get API Key**: Visit [Google AI Studio](https://aistudio.google.com/) for a free key
                2. **Add to Secrets**: In your `.streamlit/secrets.toml` file:
                   ```toml
                   GEMINI_API_KEY = "your_key_here"
                   ```
                3. **Restart App**: Refresh to see AI-powered strategic insights
                
                *Currently showing rule-based recommendations*
                """)

def display_prediction_results(probability, input_data, shap_values, shap_explainer):
    """Display prediction results with SHAP explanations and AI advice"""
    
    # Calculate improvement from baseline
    baseline = 0.5
    improvement_from_baseline = probability - baseline
    
    # Get risk assessment
    risk_level, risk_type, risk_description = get_risk_level(probability)
    
    # Main results
    st.markdown("---")
    st.subheader("Prediction Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        delta_value = f"{improvement_from_baseline*100:+.1f}%" if improvement_from_baseline != 0 else None
        st.metric(
            "Success Probability",
            f"{probability*100:.1f}%",
            delta=delta_value,
            delta_color="normal" if improvement_from_baseline >= 0 else "inverse"
        )
    
    with col2:
        if risk_type == "success":
            st.success(f"Risk Assessment: {risk_level}")
        elif risk_type == "warning":
            st.warning(f"Risk Assessment: {risk_level}")
        else:
            st.error(f"Risk Assessment: {risk_level}")
        st.caption(risk_description)
    
    with col3:
        improvement_direction = "Maintain and scale" if probability >= 0.7 else "Optimize strategies" if probability >= 0.5 else "Focus on improvements"
        st.info(f"Recommendation: {improvement_direction}")
    
    # Enhanced Visualization Section
    st.markdown("### Success Analysis Dashboard")
    
    viz_col1, viz_col2 = st.columns([2, 1])
    
    with viz_col1:
        fig_gauge = create_enhanced_gauge_chart(probability)
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with viz_col2:
        fig_breakdown = create_success_breakdown(input_data, probability)
        st.plotly_chart(fig_breakdown, use_container_width=True)
        
        st.markdown("#### Key Metrics")
        st.metric("Funding", f"${input_data['funding_total_usd']:,}")
        st.metric("Relationships", f"{input_data['relationships']}")
        st.metric("Milestones", f"{input_data['milestones']}")
    
    # SHAP Explanation Section
 # SHAP Explanation Section
    if shap_explainer is not None and shap_values is not None:
        display_shap_explanations(shap_values, shap_explainer, probability)
        
        # Get SHAP breakdown for AI advisor
        shap_breakdown = shap_explainer.get_prediction_breakdown(shap_values)
        feature_importance = shap_explainer.get_feature_importance(shap_values)
        
        # Display AI Strategic Advice
        display_ai_strategic_advice(input_data, probability, shap_breakdown, feature_importance)
    else:
        st.warning("""
        **Advanced Model Explanations**: 
        Install SHAP for detailed feature impact analysis: `pip install shap`
        
        This will show exactly which factors influenced the prediction and how much each feature contributed.
        """)
    
    # Strategic recommendations (keep existing ones as fallback)
    st.markdown("---")
    st.subheader("Strategic Recommendations")
    generate_recommendations(input_data, probability, improvement_from_baseline)

def display_shap_explanations(shap_values, shap_explainer, probability):
    """Display detailed SHAP explanations"""
    st.markdown("---")
    st.subheader("AI Model Explanation")
    st.markdown("""
    **How the AI reached this prediction:** 
    Below is a detailed breakdown showing which factors most influenced the prediction and how each feature contributed to the final score.
    """)
    
    # Get feature importance
    feature_importance = shap_explainer.get_feature_importance(shap_values)
    
    # Top features
    st.markdown("#### Most Influential Factors")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Positive Drivers** (Increased Success Chance)")
        positive_features = {}
        for feature, importance in feature_importance.items():
            # Find the original feature index
            for i, orig_feature in enumerate(shap_explainer.feature_names):
                if shap_explainer._clean_feature_name(orig_feature) == feature:
                    if shap_values.values[0, i] > 0:
                        positive_features[feature] = {
                            'importance': importance,
                            'shap_value': shap_values.values[0, i]
                        }
                    break
        
        for feature, data in list(positive_features.items())[:5]:
            st.success(f"**{feature}**: +{data['shap_value']:.3f} impact")
    
    with col2:
        st.markdown("**Negative Drivers** (Decreased Success Chance)")
        negative_features = {}
        for feature, importance in feature_importance.items():
            # Find the original feature index
            for i, orig_feature in enumerate(shap_explainer.feature_names):
                if shap_explainer._clean_feature_name(orig_feature) == feature:
                    if shap_values.values[0, i] < 0:
                        negative_features[feature] = {
                            'importance': importance,
                            'shap_value': shap_values.values[0, i]
                        }
                    break
        
        for feature, data in list(negative_features.items())[:5]:
            st.error(f"**{feature}**: {data['shap_value']:.3f} impact")
    
    # Detailed feature impact - Use summary plot as fallback
    st.markdown("#### Detailed Feature Impact Analysis")
    
    # Try waterfall plot first, fallback to summary plot if it fails
    try:
        fig_waterfall = shap_explainer.create_shap_waterfall_plot(shap_values)
        st.plotly_chart(fig_waterfall, use_container_width=True)
    except Exception as e:
        st.warning(f"Waterfall plot unavailable: {e}")
        # Fallback to summary plot
        fig_summary = shap_explainer.create_shap_summary_plot(shap_values)
        st.plotly_chart(fig_summary, use_container_width=True)
    
    # Feature impact table
    st.markdown("#### Complete Impact Breakdown")
    
    breakdown = shap_explainer.get_prediction_breakdown(shap_values)
    
    impact_data = []
    for feature in breakdown['features'][:15]:  # Show top 15 features
        impact_data.append({
            'Feature': feature['feature'],
            'Impact': feature['impact'],
            'Contribution': f"{feature['contribution']:+.4f}",
            'Absolute Impact': f"{feature['abs_impact']:.4f}"
        })
    
    impact_df = pd.DataFrame(impact_data)
    st.dataframe(impact_df, use_container_width=True, hide_index=True)
    
    # Base value information
    st.info(f"**Baseline Prediction**: {breakdown['base_value']:.3f} (average across all startups)")
    st.info(f"**Your Final Score**: {probability:.3f}")
    
    # Interpretation guide
    with st.expander("How to Interpret These Results"):
        st.markdown("""
        **Understanding SHAP Values:**
        
        - **Baseline Value**: The average prediction across all startups in our dataset
        - **Positive Values**: Features that increase your success probability above baseline
        - **Negative Values**: Features that decrease your success probability below baseline
        - **Magnitude**: How strongly each feature influences the prediction
        
        **Actionable Insights:**
        - Focus on improving features with large negative impacts
        - Maintain and leverage features with large positive impacts  
        - Small impacts indicate areas with limited influence on success
        
        **Example**: If "Funding Rounds" shows +0.08, it means your number of funding rounds 
        increased the prediction by 8% above the baseline.
        """)

def generate_recommendations(input_data, probability, improvement_from_baseline):
    """Generate personalized recommendations based on input data"""
    
    st.markdown("### Priority Actions")
    
    # Create columns for recommendations
    rec_col1, rec_col2 = st.columns(2)
    
    recommendations = []
    
    # Funding-related recommendations
    if input_data['funding_total_usd'] < 1000000:
        recommendations.append(("HIGH IMPACT", "Increase total funding to $1M+", 
                              "Funding amount significantly impacts success probability"))
    
    if input_data['funding_rounds'] < 2:
        recommendations.append(("HIGH IMPACT", "Secure additional funding rounds", 
                              "Multiple funding rounds demonstrate investor confidence"))
    
    if input_data['has_VC'] == 0:
        recommendations.append(("MEDIUM IMPACT", "Pursue venture capital funding", 
                              "VC backing strongly correlates with success"))
    
    if input_data['relationships'] < 5:
        recommendations.append(("HIGH IMPACT", "Build strategic partnerships", 
                              "Business relationships are key growth drivers"))
    
    if input_data['milestones'] < 4:
        recommendations.append(("MEDIUM IMPACT", "Achieve more business milestones", 
                              "Track record of execution builds credibility"))
    
    if input_data['avg_participants'] < 3:
        recommendations.append(("MEDIUM IMPACT", "Diversify investor base", 
                              "Multiple investors provide validation and support"))
    
    # Display recommendations
    with rec_col1:
        for i, (priority, action, reason) in enumerate(recommendations[:3]):
            if priority == "HIGH IMPACT":
                st.error(f"**{action}**\n\n*{reason}*")
            else:
                st.warning(f"**{action}**\n\n*{reason}*")
    
    with rec_col2:
        for i, (priority, action, reason) in enumerate(recommendations[3:]):
            if priority == "HIGH IMPACT":
                st.error(f"**{action}**\n\n*{reason}*")
            else:
                st.warning(f"**{action}**\n\n*{reason}*")
    
    if probability >= 0.7:
        st.success("**Continue Current Strategy** - Your startup shows strong fundamentals. Focus on scaling successful initiatives.")
    
    # Quick wins
    st.markdown("### Quick Wins")
    quick_col1, quick_col2 = st.columns(2)
    
    with quick_col1:
        if input_data['relationships'] < 8:
            st.info("**Network Expansion**: Attend 2 industry events this month to build connections")
        if input_data['milestones'] < 6:
            st.info("**Quick Milestone**: Complete one product enhancement or feature launch")
    
    with quick_col2:
        if input_data['has_angel'] == 0:
            st.info("**Angel Outreach**: Connect with 5 angel investors in your network")
        if improvement_from_baseline < 0:
            st.info("**Competitive Analysis**: Study 3 successful competitors in your category")

if __name__ == "__main__":
    main()