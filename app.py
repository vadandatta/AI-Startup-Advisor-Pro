import streamlit as st
from PIL import Image, ImageDraw

# Page configuration
st.set_page_config(
    page_title="AI Startup Advisor Pro",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== Helper: Create placeholder profile image =====
def create_placeholder_image(initials="MB", size=150):
    img = Image.new('RGB', (size, size), color=(102, 126, 234))
    draw = ImageDraw.Draw(img)
    # Use a more accurate text positioning
    from PIL import ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 60)
    except:
        font = ImageFont.load_default()
    
    # Get text bounding box
    bbox = draw.textbbox((0, 0), initials, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Center the text
    x = (size - text_width) // 2
    y = (size - text_height) // 2
    draw.text((x, y), initials, fill="white", font=font)
    return img

# ===== White Text Styling =====
st.markdown(
    """
    <style>
    .stApp {
    }
    h1, h2, h3, h4, h5, h6, p, li, span, div {
        color: white !important;
    }
    .stMarkdown {
        color: white !important;
    }
    .stInfo {
        background-color: #1a1d29;
        border: 1px solid #2d3748;
    }
    .stButton button {
        color: white;
        border: 1px solid #4a5568;
    }
    .stSidebar {
        background-color: #1a1d29;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ===== Sidebar =====
with st.sidebar:
    st.markdown("### Student Info")
    st.markdown("""
    **Vadan Datta**  
    **Roll No:** 2023BCS0165  
    **Project:** AI Startup Advisor Pro
    """)

# ===== Header =====
st.markdown(
    """
    <div style='
        text-align:center;
        padding: 2rem;
        border-radius:15px;
        color:white;
        margin-bottom:30px;
    '>
        <h1 style='color:white; margin:0;'>AI Startup Advisor Pro</h1>
        <p style='color:white; margin:0; font-size:1.2rem;'>Intelligent Startup Success Prediction Platform</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ===== Main Content =====
main_col, profile_col = st.columns([2, 1])

# -------- Left Column --------
with main_col:
    st.subheader("Project Abstract")
    st.markdown("""
     The *AI Startup Advisor Pro* is an advanced machine learning platform designed to predict 
            startup success probability and provide actionable insights for entrepreneurs and investors. 
            This comprehensive system analyzes multiple critical factors including funding patterns, 
            team composition, market positioning, and growth metrics to deliver accurate success predictions.
           
    """)

    st.subheader("Core Features")
    features = [
        ("Success Prediction", "Real-time probability scoring with neural networks"),
        ("Feature Analysis", "SHAP-based feature importance explaining model decisions"),
        ("AI Strategic Advisor", "Personalized recommendations powered by Google Gemini AI")
    ]
    
    feat_col1, feat_col2, feat_col3 = st.columns(3)
    for col, (title, desc) in zip([feat_col1, feat_col2, feat_col3], features):
        with col:
            st.markdown(
                f"""
                <div style='
                    background: #1a1d29;
                    padding: 1.5rem;
                    border-radius: 10px;
                    margin-bottom: 1rem;
                    height: 240px;
                '>
                    <h4 style='color:white; margin-top:0;'>{title}</h4>
                    <p style='color:white;'>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.subheader("Technical Stack")
    tech_col1, tech_col2 = st.columns(2)
    with tech_col1:
        st.markdown("""
        **Machine Learning:**  
        • TensorFlow/Keras  
        • Scikit-learn  
        • SHAP  
        • Pandas  

        **Backend:**  
        • Streamlit  
        • Joblib
        """)
    with tech_col2:
        st.markdown("""
        **Frontend:**  
        • Plotly Visualizations  
        • Custom Components  

        **APIs:**  
        • Google Gemini AI  
        • Custom ML Pipelines  
        • Data Validation
        """)

    st.subheader("Get Started")
    st.markdown("""
    Click below to explore:  
    • **Predict Success**: Startup probability  
    • **View Analytics**: Industry trends  
    • **Learn More**: Project details
    """)
    
    # Navigation buttons
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🎯 Predict", use_container_width=True):
            st.switch_page("pages/1_Predict.py")
    with col2:
        if st.button("📊 Analytics", use_container_width=True):
            st.switch_page("pages/2_Analytics.py")
    with col3:
        if st.button("ℹ️ About", use_container_width=True):
            st.switch_page("pages/3_About.py")

# -------- Right Column (Profile) --------
with profile_col:
    # Profile Section with centered content
    st.markdown(
        """
            <h3 style='color:white; margin-bottom: 1.5rem;'>Developer Profile</h3>
        """,
        unsafe_allow_html=True
    )
    
    # Profile Image - Centered
    try:
        profile_img = Image.open("assets/IAM.png")
    except:
        profile_img = create_placeholder_image()
    
    # Center the image using columns
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(profile_img, width=150)  # Fixed: removed use_column_width parameter
    
    st.markdown(
        """
            <h4 style='color:white; margin-top: 1rem;'>Vadan Datta.P</h4>
            <p style='color:white; margin: 0.5rem 0;'><strong>Roll No:</strong> 2023BCS0165</p>
            <p style='color:white; margin: 0.5rem 0;'><strong>Project:</strong> AI Startup Advisor Pro</p>
            <p style='color:white; margin: 0.5rem 0;'><strong>Domain:</strong> ML & Business Intelligence</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Academic Info
    st.markdown(
        """
        <div style='
            background: #1a1d29;
            padding: 1.5rem;
            border-radius: 10px;
        '>
            <h4 style='color:white;'>Academic Info</h4>
            <p style='color:white; margin: 0.5rem 0;'><strong>Course:</strong> CSE311 Artificial Intelligence</p>
            <p style='color:white; margin: 0.5rem 0;'><strong>Year:</strong> 2025</p>
            <p style='color:white; margin: 0.5rem 0;'><strong>Institution:</strong> IIIT Kottayam</p>
            <p style='color:white; margin: 0.5rem 0;'><strong>Supervisor:</strong> Dr. Sushitha Susan Joseph</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# ===== Footer =====
st.markdown("---")
st.markdown(
    """
    <div style='text-align:center; color:white; padding:2rem;'>
        <p><strong>AI Startup Advisor Pro</strong> • Developed by Vadan Datta</p>
        <p>Built using Streamlit, TensorFlow, and Scikit-learn</p>
        <p>2025 Academic Project - Artificial Intelligence</p>
    </div>
    """,
    unsafe_allow_html=True
)