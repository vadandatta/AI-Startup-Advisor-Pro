# AI Startup Advisor Pro 🚀

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-red)
![License](https://img.shields.io/badge/License-MIT-green)

**Startup Success Prediction using Deep Learning & Explainable AI**

## 📋 Abstract
The startup ecosystem faces a staggering 90% failure rate. Traditional methods of evaluation often rely on subjective "gut feelings" and limited data. **AI Startup Advisor Pro** is an intelligent system designed to predict startup success probability by analyzing key business metrics (funding, team composition, market positioning).

Beyond simple prediction, this project integrates **SHAP (Explainable AI)** to visualize *why* a startup is succeeding or failing, and utilizes **Google Gemini AI** to provide personalized strategic recommendations.

## ✨ Key Features
* **Success Prediction Engine:** A Deep Neural Network (ANN) that predicts the probability of a startup's success (Acquired vs. Closed).
* **Explainable AI (XAI):** Uses SHAP (SHapley Additive explanations) to show exactly which features (e.g., Relationships, Funding Rounds) drove the prediction.
* **AI Strategic Advisor:** Integrated with **Google Gemini API** to generate actionable business strategies based on the risk analysis.
* **Interactive Dashboard:** A user-friendly web interface built with Streamlit for real-time inputs and visualization.

## 🛠️ Tech Stack
* **Frontend:** Streamlit
* **Deep Learning:** TensorFlow / Keras
* **Data Processing:** Pandas, NumPy, Scikit-learn
* **Explainability:** SHAP
* **GenAI Integration:** Google Gemini API
* **Visualization:** Plotly, Matplotlib

## 🧠 Model Architecture
The core prediction model is a Feed-Forward Neural Network trained on historical startup data:
* **Input Layer:** 10+ processed features (One-Hot Encoded & Scaled).
* **Hidden Layers:** * 128 Neurons (ReLU) + Dropout (30%)
    * 64 Neurons (ReLU) + Dropout (20%)
    * 32 Neurons (ReLU) + Dropout (10%)
* **Output Layer:** Sigmoid Activation (Probability Score).

## 📊 Performance Metrics
The model was trained on the Kaggle Startup Success Prediction dataset and achieved the following results on the test set:
* **Accuracy:** ~74.05%
* **ROC-AUC Score:** 0.77
* **Recall (Sensitivity):** 83.3% (Highly effective at identifying successful startups)
* **Precision:** 78.1%

## 📂 Dataset
The model was trained using the **Startup Success Prediction Dataset** from Kaggle, containing over 900 startups with features such as:
* Funding Total (USD)
* Number of Funding Rounds
* Strategic Relationships
* Investor Types (VC vs. Angel)
* Geography & Category

## 🚀 Installation & Setup

1.  **Clone the repository**
    ```bash
    git clone [https://github.com/yourusername/ai_project.git](https://github.com/yourusername/ai_project.git)
    cd ai_project
    ```

2.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up API Keys**
    To use the AI Advisor feature, you need a Google Gemini API key.
    * Create a file named `.streamlit/secrets.toml`
    * Add your key:
        ```toml
        GOOGLE_API_KEY = "your_google_gemini_api_key_here"
        ```

4.  **Run the Application**
    ```bash
    streamlit run app.py
    ```

## 🔮 Future Scope
* **Global Data:** Expanding the dataset beyond US-based startups.
* **Real-time Data:** Integrating live market trends and news sentiment analysis.
* **Pitch Deck Analysis:** Using NLP to analyze uploaded PDF business plans.

## 👤 Author
**Vadan Datta Pediredla** *Indian Institute of Information Technology, Kottayam* *Roll No: 2023BCS0165*

---
*This project was developed as part of the CSE 311 Artificial Intelligence course.*
