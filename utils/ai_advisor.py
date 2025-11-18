import google.generativeai as genai
import pandas as pd
import os
from dotenv import load_dotenv
import streamlit as st

# Load environment variables
load_dotenv()

class AIStartupAdvisor:
    def __init__(self):
        self.api_key = os.getenv('GEMINI_API_KEY') or st.secrets.get('GEMINI_API_KEY')
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-2.5-flash')
        else:
            self.model = None
    
    def is_configured(self):
        return self.model is not None
    
    def generate_strategic_advice(self, input_data, probability, shap_breakdown, feature_importance):
        """Generate concise, paragraph-style strategic advice"""
        
        if not self.is_configured():
            return self._get_fallback_advice(input_data, probability, shap_breakdown, feature_importance)
        
        try:
            prompt = self._create_concise_prompt(input_data, probability, shap_breakdown, feature_importance)
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            st.error(f"AI Advisor Error: {e}")
            return self._get_fallback_advice(input_data, probability, shap_breakdown, feature_importance)
    
    def _create_concise_prompt(self, input_data, probability, shap_breakdown, feature_importance):
        """Create prompt for concise, paragraph-style advice"""
        
        # Get top positive and negative drivers
        top_positive = []
        top_negative = []
        
        for feature in shap_breakdown['features'][:8]:
            if feature['shap_value'] > 0:
                top_positive.append(feature)
            else:
                top_negative.append(feature)
        
        prompt = f"""
        You are a startup growth advisor. Provide concise, actionable strategic advice in 2-3 clear paragraphs.

        STARTUP SNAPSHOT:
        - Success Probability: {probability:.1%}
        - Funding: ${input_data['funding_total_usd']:,} over {input_data['funding_rounds']} rounds
        - Key Metrics: {input_data['relationships']} relationships, {input_data['milestones']} milestones
        - Investors: {'Angel + VC' if input_data['has_angel'] and input_data['has_VC'] else 'Angel only' if input_data['has_angel'] else 'VC only' if input_data['has_VC'] else 'No major investors'}
        - Industry: {input_data['category_code']}, Location: {input_data['state_code']}

        STRENGTHS (positive drivers):
        {', '.join([f['feature'] for f in top_positive[:3]])}

        AREAS FOR IMPROVEMENT (negative drivers):
        {', '.join([f['feature'] for f in top_negative[:3]])}

        Provide advice in this format:

        FIRST PARAGRAPH: Overall assessment - summarize the current position and immediate outlook in 2-3 sentences.

        SECOND PARAGRAPH: Key recommendations - provide 2-3 specific, actionable strategies focusing on the most critical areas for improvement.

        THIRD PARAGRAPH: Growth opportunities - suggest how to leverage existing strengths for accelerated growth.

        Keep it concise, practical, and focused on measurable outcomes. Avoid jargon and bullet points.
        """
        
        return prompt
    
    def _get_fallback_advice(self, input_data, probability, shap_breakdown, feature_importance):
        """Provide clean fallback advice"""
        
        if probability >= 0.7:
            return f"""Your startup shows strong potential with a {probability:.1%} success probability. You've built a solid foundation with ${input_data['funding_total_usd']:,} in funding and {input_data['relationships']} strategic relationships.

Focus on scaling your successful strategies and expanding your market reach. Consider optimizing your investor relationships and building on your current momentum to accelerate growth.

Leverage your strengths in funding rounds and business milestones to secure additional partnerships and explore new market opportunities."""
        
        elif probability >= 0.5:
            return f"""Your startup is in a promising position with a {probability:.1%} success probability. You have good fundamentals with {input_data['funding_rounds']} funding rounds and {input_data['milestones']} achieved milestones.

To improve your chances, focus on strengthening your investor network and building more strategic partnerships. Consider setting clearer quarterly objectives to demonstrate consistent progress.

Your current funding and relationship base provide a good platform for growth - focus on converting these advantages into measurable business outcomes."""
        
        else:
            return f"""Your startup has a {probability:.1%} success probability, indicating significant improvement opportunities. The analysis suggests focusing on core business fundamentals.

Immediate priorities should include securing additional funding rounds, building more strategic partnerships, and achieving key business milestones. Consider refining your business model to better align with market opportunities.

While challenges exist, your current assets provide a foundation to build upon. Focus on demonstrating consistent progress and building investor confidence through measurable achievements."""

# Singleton instance
_ai_advisor = None

def get_ai_advisor():
    global _ai_advisor
    if _ai_advisor is None:
        _ai_advisor = AIStartupAdvisor()
    return _ai_advisor