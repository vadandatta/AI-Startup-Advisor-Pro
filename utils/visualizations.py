import plotly.graph_objects as go
import plotly.express as px
import numpy as np

def create_gauge_chart(probability):
    """Create a professional gauge chart for probability display"""
    
    # Define color based on probability
    if probability >= 0.7:
        gauge_color = "#059669"  # Success green
    elif probability >= 0.5:
        gauge_color = "#d97706"  # Warning amber
    else:
        gauge_color = "#dc2626"  # Error red
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={
            'text': "Success Probability",
            'font': {'size': 20, 'color': "#ffffff"}
        },
        delta={
            'reference': 50,
            'increasing': {'color': "#059669"},
            'decreasing': {'color': "#dc2626"}
        },
        gauge={
            'axis': {
                'range': [None, 100],
                'tickwidth': 1,
                'tickcolor': "#ffffff",
                'tickformat': '.0f%'
            },
            'bar': {'color': gauge_color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#cbd5e1",
            'steps': [
                {'range': [0, 30], 'color': '#fef2f2'},
                {'range': [30, 50], 'color': '#fffbeb'},
                {'range': [50, 70], 'color': '#f0fdf4'},
                {'range': [70, 100], 'color': '#ecfdf5'}],
            'threshold': {
                'line': {'color': "#ffffff", 'width': 3},
                'thickness': 0.8,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=50, r=50, t=80, b=50),
        font={'color': "#1e293b", 'family': "Arial"},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def create_enhanced_gauge_chart(probability):
    """Create an enhanced gauge chart with better visualization"""
    
    # Define colors and ranges
    if probability >= 0.7:
        gauge_color = "#059669"  # Success green
        risk_level = "Low Risk"
        risk_color = "#059669"
    elif probability >= 0.5:
        gauge_color = "#d97706"  # Warning amber
        risk_level = "Moderate Risk"
        risk_color = "#d97706"
    else:
        gauge_color = "#dc2626"  # Error red
        risk_level = "High Risk"
        risk_color = "#dc2626"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={
            'text': f"SUCCESS PROBABILITY<br><span style='font-size:0.8em;color:{risk_color};font-weight:bold'>{risk_level}</span>",
            'font': {'size': 20, 'color': "#ffffff"}
        },
        delta={
            'reference': 50,
            'increasing': {'color': "#059669"},
            'decreasing': {'color': "#dc2626"},
            'position': "top"
        },
        number={
            'suffix': "%",
            'font': {'size': 40, 'color': "#ffffff", 'family': "Arial Black"}
        },
        gauge={
            'axis': {
                'range': [None, 100],
                'tickwidth': 2,
                'tickcolor': "#ffffff",
                'dtick': 10,
                'tickformat': '.0f%',
                'tickfont': {'size': 12, 'color': '#64748b'}
            },
            'bar': {
                'color': gauge_color,
                'thickness': 0.75
            },
            'bgcolor': "white",
            'borderwidth': 3,
            'bordercolor': "#e2e8f0",
            'steps': [
                {'range': [0, 30], 'color': '#fef2f2', 'thickness': 0.8},
                {'range': [30, 50], 'color': '#fffbeb', 'thickness': 0.8},
                {'range': [50, 70], 'color': '#f0fdf4', 'thickness': 0.8},
                {'range': [70, 100], 'color': '#ecfdf5', 'thickness': 0.8}],
            'threshold': {
                'line': {'color': "#ffffff", 'width': 4},
                'thickness': 0.9,
                'value': probability * 100
            }
        }
    ))
    
    # Add risk level annotations
    fig.add_annotation(
        x=0.5, y=0.3,
        text=f"Baseline: 50%",
        showarrow=False,
        font={'size': 12, 'color': "#ffffff"},
        xanchor='center'
    )
    
    fig.update_layout(
        height=400,
        margin=dict(l=50, r=50, t=100, b=50),
        font={'family': "Arial"},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

def create_success_breakdown(input_data, probability):
    """Create a breakdown of success factors"""
    
    # Calculate individual factor scores (simplified for demo)
    factors = {
        "Funding Strength": min(input_data['funding_total_usd'] / 2000000, 1.0),
        "Investor Diversity": min(input_data['avg_participants'] / 6, 1.0),
        "Strategic Relationships": min(input_data['relationships'] / 15, 1.0),
        "Business Milestones": min(input_data['milestones'] / 8, 1.0),
        "Funding Rounds": min(input_data['funding_rounds'] / 5, 1.0)
    }
    
    fig = go.Figure()
    
    for factor, score in factors.items():
        fig.add_trace(go.Bar(
            y=[factor],
            x=[score * 100],
            orientation='h',
            name=factor,
            hovertemplate=f'{factor}: {score*100:.1f}%<extra></extra>',
            marker_color='#2563eb'
        ))
    
    fig.update_layout(
        title="Success Factor Analysis",
        xaxis_title="Score (%)",
        yaxis_title="Factors",
        height=300,
        showlegend=False,
        font={'color': "#ffffff"},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(range=[0, 100])
    )
    
    return fig

def create_feature_importance_plot(feature_scores):
    """Create horizontal bar chart for feature importance"""
    features = list(feature_scores.keys())
    scores = list(feature_scores.values())
    
    fig = go.Figure(go.Bar(
        x=scores,
        y=features,
        orientation='h',
        marker_color='#4ECDC4'
    ))
    
    fig.update_layout(
        title="Key Success Factors Impact",
        xaxis_title="Relative Importance",
        yaxis_title="Features",
        height=400,
        showlegend=False
    )
    
    return fig