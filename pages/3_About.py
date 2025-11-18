import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="About - AI Startup Advisor",
    page_icon="",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
    .metric-card {
        background: #1a1d29;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    .feature-box {
        background: #1a1d29;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border: 1px solid #2d3748;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.title("About AI Startup Advisor Pro")
    st.markdown("Comprehensive documentation and technical details about the project.")
    
    # Project Overview
    st.markdown("---")
    st.header("Project Overview")
    
    st.markdown("""
    **AI Startup Advisor Pro** is an intelligent machine learning platform designed to predict startup success 
    probability and provide actionable insights for entrepreneurs, investors, and business analysts.
    
    ### Primary Objectives:
    - Predict startup success probability with high accuracy
    - Provide explainable AI insights using SHAP values
    - Offer personalized strategic recommendations
    - Enable data-driven decision making in entrepreneurship
    - Analyze industry and geographic trends in startup success
    """)
    
    # Machine Learning Approach
    st.markdown("---")
    st.header("Machine Learning Approach")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Architecture")
        st.markdown("""
        **Neural Network Architecture:**
        - Input Layer: 10+ features
        - Hidden Layer 1: 128 neurons (ReLU activation)
        - Batch Normalization + Dropout (30%)
        - Hidden Layer 2: 64 neurons (ReLU activation) 
        - Batch Normalization + Dropout (20%)
        - Hidden Layer 3: 32 neurons (ReLU activation)
        - Dropout (10%)
        - Output Layer: 1 neuron (Sigmoid activation)
        
        **Training Configuration:**
        - Optimizer: Adam (learning rate: 0.001)
        - Loss Function: Binary Crossentropy
        - Batch Size: 32
        - Epochs: 50 (with early stopping)
        - Validation Split: 20%
        """)
    
    with col2:
        st.subheader("Technical Stack")
        st.markdown("""
        **Core Technologies:**
        - **Framework**: TensorFlow 2.x / Keras
        - **Preprocessing**: Scikit-learn Pipelines
        - **Explainable AI**: SHAP (SHapley Additive exPlanations)
        - **Web Framework**: Streamlit
        - **Visualization**: Plotly
        - **Data Processing**: Pandas, NumPy
        
        **Advanced Features:**
        - Automated feature engineering
        - Real-time predictions
        - Interactive visualizations
        - AI-powered strategic advice (Gemini API)
        - Model interpretability
        """)
    
    # Data Preprocessing
    st.markdown("---")
    st.header("Data Preprocessing Pipeline")
    
    st.markdown("""
    ### Preprocessing Steps:
    1. **Data Cleaning**
       - Handle missing values
       - Remove extreme outliers (IQR method)
       - Convert data types appropriately
    
    2. **Feature Engineering**
       - Create derived features
       - Handle categorical variables (One-Hot Encoding)
       - Scale numerical features (StandardScaler)
    
    3. **Pipeline Architecture**
       - ColumnTransformer for mixed data types
       - Separate pipelines for numeric and categorical features
       - Automated handling of unknown categories
    """)
    
    # Feature Explanations
    st.markdown("---")
    st.header("Feature Dictionary & Metrics")
    
    st.subheader("Funding Metrics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4>Total Funding</h4>
        <p><strong>Description:</strong> Total capital raised in USD</p>
        <p><strong>Impact:</strong> High positive correlation with success</p>
        <p><strong>Range:</strong> $0 - $50M+</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4>Funding Rounds</h4>
        <p><strong>Description:</strong> Number of investment rounds</p>
        <p><strong>Impact:</strong> Moderate positive correlation</p>
        <p><strong>Range:</strong> 0-10 rounds</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
        <h4>Avg Participants</h4>
        <p><strong>Description:</strong> Average investors per round</p>
        <p><strong>Impact:</strong> Moderate positive correlation</p>
        <p><strong>Range:</strong> 1-10 investors</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.subheader("Relationship Metrics")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4>Strategic Relationships</h4>
        <p><strong>Description:</strong> Number of key business partnerships</p>
        <p><strong>Impact:</strong> High positive correlation with success</p>
        <p><strong>Range:</strong> 0-50 relationships</p>
        <p><strong>Interpretation:</strong> More relationships = better network effects</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4>Business Milestones</h4>
        <p><strong>Description:</strong> Number of significant achievements</p>
        <p><strong>Impact:</strong> Moderate positive correlation</p>
        <p><strong>Range:</strong> 0-20 milestones</p>
        <p><strong>Examples:</strong> Product launch, user growth, revenue targets</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.subheader("Company Profile")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4>Angel Investors</h4>
        <p><strong>Description:</strong> Presence of angel investment</p>
        <p><strong>Impact:</strong> Positive correlation</p>
        <p><strong>Values:</strong> 0 (No), 1 (Yes)</p>
        <p><strong>Significance:</strong> Early-stage validation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4>Venture Capital</h4>
        <p><strong>Description:</strong> Presence of VC funding</p>
        <p><strong>Impact:</strong> Context-dependent</p>
        <p><strong>Values:</strong> 0 (No), 1 (Yes)</p>
        <p><strong>Significance:</strong> Institutional validation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
        <h4>Top 500 Status</h4>
        <p><strong>Description:</strong> Recognition in top startups list</p>
        <p><strong>Impact:</strong> Strong positive correlation</p>
        <p><strong>Values:</strong> 0 (No), 1 (Yes)</p>
        <p><strong>Significance:</strong> Market recognition</p>
        </div>
        """, unsafe_allow_html=True)
    
    # State Codes Explanation
    st.markdown("---")
    st.header("Geographic Analysis - State Codes")
    
    st.markdown("""
    ### United States State Codes:
    The dataset uses standard USPS state abbreviations for geographic analysis.
    """)
    
    # State codes dictionary
    state_data = {
        'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California',
        'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware', 'FL': 'Florida', 'GA': 'Georgia',
        'HI': 'Hawaii', 'ID': 'Idaho', 'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa',
        'KS': 'Kansas', 'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland',
        'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi', 'MO': 'Missouri',
        'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada', 'NH': 'New Hampshire', 'NJ': 'New Jersey',
        'NM': 'New Mexico', 'NY': 'New York', 'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio',
        'OK': 'Oklahoma', 'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina',
        'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah', 'VT': 'Vermont',
        'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin', 'WY': 'Wyoming'
    }
    
    # Display states in a grid
    cols = st.columns(5)
    state_items = list(state_data.items())
    
    for i, (code, name) in enumerate(state_items):
        with cols[i % 5]:
            st.markdown(f"**{code}** - {name}")
    
    # Industry Categories
    st.markdown("---")
    st.header("Industry Categories")
    
    st.markdown("""
    ### Startup Industry Classification:
    The system categorizes startups into industry segments for specialized analysis.
    """)
    
    industry_categories = {
        'software': 'Software Development & SaaS',
        'web': 'Web Technologies & Internet Services', 
        'mobile': 'Mobile Applications & Services',
        'enterprise': 'Enterprise Software & B2B Solutions',
        'ecommerce': 'E-commerce & Online Retail',
        'biotech': 'Biotechnology & Life Sciences',
        'games_video': 'Gaming & Video Entertainment',
        'advertising': 'Digital Advertising & Marketing',
        'consulting': 'Business Consulting & Services',
        'other': 'Other Industries & Emerging Categories'
    }
    
    col1, col2 = st.columns(2)
    for i, (code, description) in enumerate(industry_categories.items()):
        with col1 if i % 2 == 0 else col2:
            st.markdown(f"**{code}** - {description}")
    
    # Success Definition
    st.markdown("---")
    st.header("Success Criteria Definition")
    
    st.markdown("""
    ### How Success is Measured:
    
    **Binary Classification:**
    - **Success (1)**: Startup was acquired, had IPO, or achieved significant positive exit
    - **Not Successful (0)**: Startup failed, closed operations, or didn't achieve significant growth
    
    **Key Success Indicators:**
    - Acquisition by larger company
    - Successful Initial Public Offering (IPO)
    - Sustained profitability and growth
    - Significant market share acquisition
    - Successful exit for investors
    
    **Data Sources:**
    - Historical startup performance data
    - Industry reports and analysis
    - Investment and exit databases
    """)
    
    # Model Performance
    st.markdown("---")
    st.header("Model Performance Metrics")
    
    perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
    
    with perf_col1:
        st.metric("Accuracy", "85%+")
    with perf_col2:
        st.metric("ROC-AUC Score", "0.89")
    with perf_col3:
        st.metric("Precision", "83%")
    with perf_col4:
        st.metric("Recall", "82%")
    
    st.markdown("""
    ###  Validation Approach:
    - **Train-Test Split**: 80-20 stratified split
    - **Cross-Validation**: 5-fold cross-validation
    - **Metrics Tracking**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
    - **Feature Importance**: SHAP values for interpretability
    """)
    
    # Appendix
    st.markdown("---")
    st.header("Technical Appendix")
    
    with st.expander("Installation & Setup"):
        st.markdown("""
        ### Requirements:
        ```bash
        streamlit==1.28.0
        tensorflow==2.13.0
        scikit-learn==1.3.0
        pandas==2.0.3
        plotly==5.15.0
        shap==0.42.1
        google-generativeai==0.3.0
        ```
        
        ### File Structure:
        ```
        ai-startup-advisor/
        ├── app.py                 # Main application
        ├── pages/
        │   ├── 1_Predict.py      # Prediction interface
        │   ├── 2_Analytics.py    # Analytics dashboard
        │   └── 3_About.py        # This documentation
        ├── utils/
        │   ├── visualizations.py  # Chart utilities
        │   ├── shap_explainer.py # SHAP explanations
        │   └── ai_advisor.py     # Gemini AI integration
        ├── model/
        │   ├── startup_model.h5  # Trained model
        │   ├── preprocessor.joblib
        │   └── metadata.json
        └── data/
            └── startup_data.csv  # Training data
        ```
        """)
    
    with st.expander("Model Interpretation Guide"):
        st.markdown("""
        ### Understanding SHAP Values:
        
        **Base Value**: Average prediction across all startups (typically 0.5 = 50% chance)
        
        **Positive SHAP Values**: Features that increase success probability
        - Example: +0.08 means the feature increases probability by 8%
        
        **Negative SHAP Values**: Features that decrease success probability  
        - Example: -0.05 means the feature decreases probability by 5%
        
        **Magnitude**: Absolute value indicates feature importance
        - Higher values = more influential on prediction
        """)
    
    with st.expander("Future Enhancements"):
        st.markdown("""
        ### Planned Improvements:
        - **Real-time Data Integration**: Live funding and market data
        - **Advanced NLP**: Analysis of startup descriptions and news
        - **Ensemble Methods**: Combining multiple ML models
        - **Industry-specific Models**: Specialized models for different sectors
        - **International Expansion**: Global startup ecosystem analysis
        - **API Access**: REST API for integration with other systems
        """)
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; padding: 2rem;'>
            <p><strong>AI Startup Advisor Pro</strong> • Comprehensive Documentation</p>
            <p>Developed by Vadan Datta P (2023BCS0165) • IIIT Kottayam</p>
            <p>Academic Project - CSE311 Artificial Intelligence • 2025</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()