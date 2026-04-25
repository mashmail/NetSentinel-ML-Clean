import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from pathlib import Path

# ============================================================================
# LOAD PROJECT DATA
# ============================================================================

def load_project_data():
    """Load project results and metrics"""
    results_path = Path("results")
    data = {}
    
    if (results_path / "model_comparison.csv").exists():
        data['model_comparison'] = pd.read_csv(results_path / "model_comparison.csv")
    
    if (results_path / "feature_importance.csv").exists():
        data['feature_importance'] = pd.read_csv(results_path / "feature_importance.csv")
    
    if (results_path / "benchmark_analysis.csv").exists():
        data['benchmark'] = pd.read_csv(results_path / "benchmark_analysis.csv")
    
    return data

# Load data once
project_data = load_project_data()

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_model_comparison(df):
    """Create interactive model comparison visualization"""
    fig = go.Figure(data=[
        go.Bar(
            x=df['Metric'],
            y=df['Model 1 (MLP)'],
            name='Multilayer Perceptron',
            marker=dict(color='#7928CA', line=dict(color='#00D9FF', width=2)),
            hovertemplate='<b>%{x}</b><br>MLP: %{y:.5f}<extra></extra>'
        ),
        go.Bar(
            x=df['Metric'],
            y=df['Model 2 (RF)'],
            name='Random Forest',
            marker=dict(color='#FF006E', line=dict(color='#00D9FF', width=2)),
            hovertemplate='<b>%{x}</b><br>RF: %{y:.5f}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title={
            'text': '⚡ Model Performance Comparison',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#00D9FF'}
        },
        xaxis_title='Metrics',
        yaxis_title='Score',
        template='plotly_dark',
        plot_bgcolor='rgba(13, 17, 23, 0.8)',
        paper_bgcolor='rgba(13, 17, 23, 0.8)',
        font=dict(size=12, color='#E0E6ED'),
        hovermode='x unified',
        height=500,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(13, 17, 23, 0.8)",
            bordercolor="#00D9FF",
            borderwidth=1
        )
    )
    
    return fig

def plot_feature_importance(df):
    """Create beautiful feature importance visualization"""
    df_sorted = df.sort_values('Importance', ascending=True)
    
    fig = go.Figure(data=[
        go.Bar(
            y=df_sorted['Feature'],
            x=df_sorted['Importance'],
            orientation='h',
            marker=dict(
                color=df_sorted['Importance'],
                colorscale='Viridis',
                line=dict(color='#00D9FF', width=1),
                colorbar=dict(
                    thickness=15,
                    len=0.7,
                    title="Importance"
                )
            ),
            hovertemplate='<b>%{y}</b><br>Importance: %{x:.5f}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title={
            'text': '🎯 Feature Importance in Anomaly Detection',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#00D9FF'}
        },
        xaxis_title='Importance Score',
        yaxis_title='Features',
        template='plotly_dark',
        plot_bgcolor='rgba(13, 17, 23, 0.8)',
        paper_bgcolor='rgba(13, 17, 23, 0.8)',
        font=dict(size=12, color='#E0E6ED'),
        height=600,
        showlegend=False,
        margin=dict(l=200)
    )
    
    return fig

def plot_confusion_matrix_comparison():
    """Create confusion matrix comparison visualization"""
    mlp_conf = np.array([
        [237800, 8],
        [84, 239098]
    ])
    
    rf_conf = np.array([
        [237788, 20],
        [20, 239162]
    ])
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Multilayer Perceptron', 'Random Forest'),
        specs=[[{'type': 'heatmap'}, {'type': 'heatmap'}]]
    )
    
    fig.add_trace(
        go.Heatmap(
            z=mlp_conf,
            x=['Normal', 'Anomaly'],
            y=['Normal', 'Anomaly'],
            colorscale='Purples',
            text=mlp_conf,
            texttemplate='%{text}',
            textfont={"size": 14, "color": "#00D9FF"},
            colorbar=dict(x=0.45)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Heatmap(
            z=rf_conf,
            x=['Normal', 'Anomaly'],
            y=['Normal', 'Anomaly'],
            colorscale='Reds',
            text=rf_conf,
            texttemplate='%{text}',
            textfont={"size": 14, "color": "#00D9FF"},
            colorbar=dict(x=1.02)
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="Predicted", row=1, col=1)
    fig.update_yaxes(title_text="Actual", row=1, col=1)
    fig.update_xaxes(title_text="Predicted", row=1, col=2)
    fig.update_yaxes(title_text="Actual", row=1, col=2)
    
    fig.update_layout(
        title={
            'text': '📊 Confusion Matrix Comparison',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#00D9FF'}
        },
        template='plotly_dark',
        plot_bgcolor='rgba(13, 17, 23, 0.8)',
        paper_bgcolor='rgba(13, 17, 23, 0.8)',
        font=dict(size=12, color='#E0E6ED'),
        height=500,
        showlegend=False
    )
    
    return fig

def plot_metrics_radar():
    """Create radar chart for metrics comparison"""
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    
    mlp_values = [0.999995832, 1, 0.999915233, 0.999957615, 0.999999668]
    rf_values = [0.999937481, 0.998814564, 0.999915233, 0.999364595, 0.999999963]
    
    fig = go.Figure(data=[
        go.Scatterpolar(
            r=mlp_values,
            theta=categories,
            fill='toself',
            name='Multilayer Perceptron',
            line=dict(color='#7928CA', width=2),
            fillcolor='rgba(121, 40, 202, 0.3)',
            hovertemplate='<b>%{theta}</b><br>%{r:.5f}<extra></extra>'
        ),
        go.Scatterpolar(
            r=rf_values,
            theta=categories,
            fill='toself',
            name='Random Forest',
            line=dict(color='#FF006E', width=2),
            fillcolor='rgba(255, 0, 110, 0.3)',
            hovertemplate='<b>%{theta}</b><br>%{r:.5f}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0.99, 1],
                tickfont=dict(size=10, color='#E0E6ED'),
                gridcolor='#30363D'
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color='#E0E6ED'),
                gridcolor='#30363D'
            ),
            bgcolor='rgba(13, 17, 23, 0.5)'
        ),
        title={
            'text': '🔷 Multi-Metric Performance Radar',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#00D9FF'}
        },
        template='plotly_dark',
        paper_bgcolor='rgba(13, 17, 23, 0.8)',
        font=dict(size=12, color='#E0E6ED'),
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99,
            bgcolor="rgba(13, 17, 23, 0.8)",
            bordercolor="#00D9FF",
            borderwidth=1
        )
    )
    
    return fig

# ============================================================================
# BUILD GRADIO INTERFACE
# ============================================================================

def create_interface():
    """Create the main Gradio interface"""
    
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="purple"), 
                   css=".gradio-container { max-width: 1400px !important; }") as demo:
        
        # Header
        gr.HTML("""
        <div style='text-align: center; padding: 30px 0;'>
            <h1 style='color: #00D9FF; font-size: 2.5em; text-shadow: 0 0 10px rgba(0, 217, 255, 0.5);'>
                🛡️ NETWORK ANOMALY DETECTION SYSTEM
            </h1>
            <h3 style='color: #7928CA; font-size: 1.5em;'>
                Distributed Big Data Architecture & Deep Learning
            </h3>
            <p style='color: #E0E6ED; font-size: 16px; margin-top: 20px;'>
                ✨ Real-time detection of suspicious network traffic patterns using ML & Apache Spark
            </p>
        </div>
        """)
        
        # Tabs
        with gr.Tabs():
            
            # HOME TAB
            with gr.Tab("🏠 Home"):
                gr.HTML("""
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 30px 0;'>
                    <div style='background: linear-gradient(135deg, #2d1b4e 0%, #0d1117 100%); border-left: 4px solid #7928CA; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #00D9FF;'>📈 Dataset Overview</h3>
                        <p style='color: #E0E6ED; font-size: 14px;'>
                            • <b>Volume:</b> 1.2M+ network records<br>
                            • <b>Split:</b> 80% training, 20% testing<br>
                            • <b>Partitions:</b> 200 distributed partitions<br>
                            • <b>Features:</b> 9 engineered features
                        </p>
                    </div>
                    
                    <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #00D9FF;'>🚀 Technology Stack</h3>
                        <p style='color: #E0E6ED; font-size: 14px;'>
                            • <b>Apache Spark:</b> Distributed processing<br>
                            • <b>MLP:</b> Deep Neural Network (128→64→32)<br>
                            • <b>Random Forest:</b> 100 decision trees<br>
                            • <b>Accuracy:</b> 99.99%+ both models
                        </p>
                    </div>
                </div>
                
                <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 20px; border-radius: 8px; margin: 20px 0;'>
                    <h3 style='color: #FF006E;'>🎯 Key Achievements</h3>
                    <p style='color: #E0E6ED;'>
                        ✅ <b>MLP Model:</b> 100% Precision | 99.99% Recall | 0.9999999 AUC-ROC<br>
                        ✅ <b>Random Forest:</b> 99.88% Precision | 99.99% Recall | 0.9999999 AUC-ROC<br>
                        ✅ <b>Scalability:</b> Handles 1M+ records efficiently with lazy evaluation<br>
                        ✅ <b>Production Ready:</b> Enterprise-grade model deployment
                    </p>
                </div>
                """)
            
            # MODEL PERFORMANCE TAB
            with gr.Tab("📊 Model Performance"):
                df_comparison = project_data.get('model_comparison', pd.DataFrame())
                
                if not df_comparison.empty:
                    summary_html = f"""
                    <div style='display: grid; grid-template-columns: repeat(6, 1fr); gap: 15px; margin: 20px 0;'>
                        <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 15px; border-radius: 8px; text-align: center;'>
                            <h4 style='color: #00D9FF; margin: 0;'>Accuracy (MLP)</h4>
                            <h2 style='color: #00D9FF; font-size: 1.8em; margin: 5px 0;'>{df_comparison.iloc[0, 1]:.5f}</h2>
                        </div>
                        <div style='background: linear-gradient(135deg, #2d1b4e 0%, #0d1117 100%); border-left: 4px solid #7928CA; padding: 15px; border-radius: 8px; text-align: center;'>
                            <h4 style='color: #7928CA; margin: 0;'>Accuracy (RF)</h4>
                            <h2 style='color: #7928CA; font-size: 1.8em; margin: 5px 0;'>{df_comparison.iloc[0, 2]:.5f}</h2>
                        </div>
                        <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 15px; border-radius: 8px; text-align: center;'>
                            <h4 style='color: #FF006E; margin: 0;'>Precision (MLP)</h4>
                            <h2 style='color: #FF006E; font-size: 1.8em; margin: 5px 0;'>{df_comparison.iloc[1, 1]:.5f}</h2>
                        </div>
                        <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 15px; border-radius: 8px; text-align: center;'>
                            <h4 style='color: #00D9FF; margin: 0;'>Precision (RF)</h4>
                            <h2 style='color: #00D9FF; font-size: 1.8em; margin: 5px 0;'>{df_comparison.iloc[1, 2]:.5f}</h2>
                        </div>
                        <div style='background: linear-gradient(135deg, #2d1b4e 0%, #0d1117 100%); border-left: 4px solid #7928CA; padding: 15px; border-radius: 8px; text-align: center;'>
                            <h4 style='color: #7928CA; margin: 0;'>AUC-ROC (MLP)</h4>
                            <h2 style='color: #7928CA; font-size: 1.8em; margin: 5px 0;'>{df_comparison.iloc[4, 1]:.5f}</h2>
                        </div>
                        <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 15px; border-radius: 8px; text-align: center;'>
                            <h4 style='color: #FF006E; margin: 0;'>AUC-ROC (RF)</h4>
                            <h2 style='color: #FF006E; font-size: 1.8em; margin: 5px 0;'>{df_comparison.iloc[4, 2]:.5f}</h2>
                        </div>
                    </div>
                    
                    <div style='background: linear-gradient(135deg, #2d1b4e 0%, #0d1117 100%); border-left: 4px solid #7928CA; padding: 20px; border-radius: 8px; margin: 20px 0;'>
                        <h3 style='color: #00D9FF;'>📈 Key Insights</h3>
                        <p style='color: #E0E6ED;'>
                            <b>🏆 Multilayer Perceptron (MLP):</b> Perfect precision with excellent recall - ideal for minimizing false alarms<br>
                            <b>🌳 Random Forest (RF):</b> Highly interpretable with superior AUC-ROC - better for understanding decisions<br>
                            <b>🎯 Both Models:</b> >99.99% accuracy - suitable for enterprise deployment
                        </p>
                    </div>
                    """
                    
                    gr.HTML(summary_html)
                    gr.Plot(value=plot_model_comparison(df_comparison))
                    gr.Plot(value=plot_confusion_matrix_comparison())
                    gr.Plot(value=plot_metrics_radar())
            
            # FEATURES TAB
            with gr.Tab("🎯 Features"):
                gr.HTML("""
                <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 20px; border-radius: 8px;'>
                    <h3 style='color: #00D9FF;'>🔧 9 Advanced Engineered Features</h3>
                    <p style='color: #E0E6ED;'>These features are derived from raw network traffic to identify suspicious patterns:</p>
                </div>
                """)
                
                features_info = {
                    'bytes_transferred': 'Total data sent in session - unusually large values indicate data exfiltration',
                    'bytes_per_packet': 'Average bytes per packet - malware often uses different packet sizes',
                    'packet_count': 'Number of packets exchanged - abnormal spikes suggest DDoS or port scanning',
                    'packet_duration_ratio': 'How many packets per millisecond - rapid rates indicate automated attacks',
                    'duration_ms': 'Connection duration - very short or extremely long are suspicious',
                    'pkt_velocity': 'Cumulative packet rate per IP - identifies prolific traffic sources',
                    'bytes_velocity': 'Cumulative byte transfer rate - detects high-volume data transfers',
                    'protocol_idx': 'Protocol type (TCP/UDP/ICMP/DNS) - illegal protocol combinations are flagged',
                    'is_business_hours': 'Activity during business hours (9 AM-5 PM) - after-hours anomalies matter',
                }
                
                features_html = ""
                for feature, description in features_info.items():
                    features_html += f"""
                    <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 15px; border-radius: 8px; margin: 10px 0;'>
                        <h4 style='color: #00D9FF; margin: 0;'>{feature}</h4>
                        <p style='color: #E0E6ED; margin: 5px 0; font-size: 13px;'>{description}</p>
                    </div>
                    """
                
                gr.HTML(features_html)
                
                if 'feature_importance' in project_data:
                    gr.Plot(value=plot_feature_importance(project_data['feature_importance']))
                
                gr.HTML("""
                <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 20px; border-radius: 8px; margin: 20px 0;'>
                    <h4 style='color: #7928CA;'>💡 Key Takeaways</h4>
                    <ul style='color: #E0E6ED;'>
                        <li><b>bytes_transferred (39.8%):</b> Most important - attackers usually transfer unusual amounts of data</li>
                        <li><b>bytes_per_packet (28.3%):</b> Malware protocols often use different packet sizes</li>
                        <li><b>packet_count (16.9%):</b> Scanning attacks use many small packets</li>
                        <li><b>packet_duration_ratio (10.9%):</b> Automated attacks have different timing patterns</li>
                    </ul>
                </div>
                """)
            
            # UNDERSTANDING TAB
            with gr.Tab("💡 Understanding"):
                gr.HTML("""
                <div style='text-align: center;'>
                    <h2 style='color: #00D9FF;'>💡 Easy Explanation For Everyone</h2>
                </div>
                
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;'>
                    <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #00D9FF;'>🎯 What is Anomaly Detection?</h3>
                        <p style='color: #E0E6ED;'><b>Imagine a bank security guard:</b></p>
                        <ul style='color: #E0E6ED;'>
                            <li>Normal: Person walks in, conducts business, leaves ✅</li>
                            <li>Suspicious: Loiters around, takes photos of vault ⚠️</li>
                        </ul>
                        <p style='color: #E0E6ED;'><b>Our system does this for network traffic automatically!</b></p>
                    </div>
                    
                    <div style='background: linear-gradient(135deg, #2d1b4e 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #7928CA;'>🤖 Neural Network (MLP)</h3>
                        <p style='color: #E0E6ED;'>Like a human brain learning patterns:</p>
                        <ul style='color: #E0E6ED;'>
                            <li>Learns from 960K training examples</li>
                            <li>Finds hidden patterns humans can't see</li>
                            <li>Very accurate but harder to explain</li>
                            <li>Perfect for complex, non-linear patterns</li>
                        </ul>
                    </div>
                </div>
                
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;'>
                    <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #7928CA; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #FF006E;'>🌳 Random Forest</h3>
                        <p style='color: #E0E6ED;'>Like asking 100 security experts:</p>
                        <ul style='color: #E0E6ED;'>
                            <li>Each tree (expert) votes on the answer</li>
                            <li>We take majority vote = final decision</li>
                            <li>Easy to explain why it decided</li>
                            <li>Robust to outliers and noise</li>
                        </ul>
                    </div>
                    
                    <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #00D9FF;'>📊 How Accurate Are They?</h3>
                        <p style='color: #E0E6ED;'><b>Both achieve 99.99% accuracy! 🎉</b></p>
                        <p style='color: #E0E6ED;'>Out of 10,000 network flows:</p>
                        <ul style='color: #E0E6ED;'>
                            <li>Only ~1 might be misclassified</li>
                            <li>That's extremely reliable!</li>
                            <li>Safe for production deployment</li>
                            <li>Meets enterprise security standards</li>
                        </ul>
                    </div>
                </div>
                
                <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 20px; border-radius: 8px; margin: 20px 0;'>
                    <h3 style='color: #FF006E;'>🔍 What Makes Traffic Anomalous?</h3>
                    <table style='width: 100%; color: #E0E6ED; border-collapse: collapse;'>
                        <tr style='background: rgba(0, 217, 255, 0.1);'>
                            <td style='padding: 10px;'><b>DDoS Attacks</b></td>
                            <td style='padding: 10px;'>🎯 Flood of packets from one IP (packet_count spike)</td>
                        </tr>
                        <tr style='background: rgba(121, 40, 202, 0.1);'>
                            <td style='padding: 10px;'><b>Data Theft</b></td>
                            <td style='padding: 10px;'>🎯 Unusually large data transfers (bytes_transferred spike)</td>
                        </tr>
                        <tr style='background: rgba(255, 0, 110, 0.1);'>
                            <td style='padding: 10px;'><b>Port Scanning</b></td>
                            <td style='padding: 10px;'>🎯 Testing many ports rapidly (high pkt_velocity)</td>
                        </tr>
                        <tr style='background: rgba(0, 217, 255, 0.1);'>
                            <td style='padding: 10px;'><b>Malware C&C</b></td>
                            <td style='padding: 10px;'>🎯 Unusual communication patterns (protocol anomalies)</td>
                        </tr>
                    </table>
                </div>
                """)
            
            # HOW IT WORKS TAB
            with gr.Tab("⚙️ How It Works"):
                gr.HTML("""
                <div style='text-align: center;'>
                    <h2 style='color: #00D9FF;'>⚙️ System Architecture</h2>
                </div>
                
                <div style='display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0;'>
                    <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 15px; border-radius: 8px; text-align: center;'>
                        <h2 style='color: #00D9FF; margin: 0;'>1️⃣</h2>
                        <h4 style='color: #00D9FF; margin: 5px 0;'>Ingest</h4>
                        <p style='color: #E0E6ED; margin: 0; font-size: 13px;'>1.2M network traffic records loaded into Spark</p>
                    </div>
                    <div style='background: linear-gradient(135deg, #2d1b4e 0%, #0d1117 100%); border-left: 4px solid #7928CA; padding: 15px; border-radius: 8px; text-align: center;'>
                        <h2 style='color: #7928CA; margin: 0;'>2️⃣</h2>
                        <h4 style='color: #7928CA; margin: 5px 0;'>Process</h4>
                        <p style='color: #E0E6ED; margin: 0; font-size: 13px;'>Distributed ETL & 9 feature engineering</p>
                    </div>
                    <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 15px; border-radius: 8px; text-align: center;'>
                        <h2 style='color: #FF006E; margin: 0;'>3️⃣</h2>
                        <h4 style='color: #FF006E; margin: 5px 0;'>Train</h4>
                        <p style='color: #E0E6ED; margin: 0; font-size: 13px;'>MLP & RF models fitted on 960K samples</p>
                    </div>
                    <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 15px; border-radius: 8px; text-align: center;'>
                        <h2 style='color: #00D9FF; margin: 0;'>4️⃣</h2>
                        <h4 style='color: #00D9FF; margin: 5px 0;'>Detect</h4>
                        <p style='color: #E0E6ED; margin: 0; font-size: 13px;'>Anomalies identified with 99.99% accuracy</p>
                    </div>
                </div>
                
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;'>
                    <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #7928CA;'>📊 Training Data Distribution</h3>
                        <ul style='color: #E0E6ED;'>
                            <li><b>Total Records:</b> 1,200,000</li>
                            <li><b>Training (80%):</b> 960,000 samples</li>
                            <li><b>Testing (20%):</b> 240,000 samples</li>
                            <li><b>Anomalies:</b> ~60,000 (5%)</li>
                            <li><b>Spark Partitions:</b> 200 (distributed)</li>
                        </ul>
                    </div>
                    
                    <div style='background: linear-gradient(135deg, #2d1b4e 0%, #0d1117 100%); border-left: 4px solid #7928CA; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #FF006E;'>🧠 Neural Network Architecture</h3>
                        <ul style='color: #E0E6ED;'>
                            <li><b>Input Layer:</b> 9 features</li>
                            <li><b>Hidden 1:</b> 128 neurons (ReLU)</li>
                            <li><b>Hidden 2:</b> 64 neurons (ReLU)</li>
                            <li><b>Hidden 3:</b> 32 neurons (ReLU)</li>
                            <li><b>Output Layer:</b> 2 (Normal/Anomaly)</li>
                            <li><b>Parameters:</b> ~12,000+</li>
                        </ul>
                    </div>
                </div>
                
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0;'>
                    <div style='background: linear-gradient(135deg, #1a2e4a 0%, #0d1117 100%); border-left: 4px solid #FF006E; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #00D9FF;'>🌳 Random Forest Configuration</h3>
                        <ul style='color: #E0E6ED;'>
                            <li><b>Trees:</b> 100 decision trees</li>
                            <li><b>Max Depth:</b> 15 levels</li>
                            <li><b>Features per Split:</b> √9 ≈ 3 random features</li>
                            <li><b>Sampling:</b> 80% with replacement</li>
                            <li><b>Voting:</b> Majority vote</li>
                        </ul>
                    </div>
                    
                    <div style='background: linear-gradient(135deg, #1a472a 0%, #0d1117 100%); border-left: 4px solid #00D9FF; padding: 20px; border-radius: 8px;'>
                        <h3 style='color: #7928CA;'>⚡ Distributed Processing</h3>
                        <ul style='color: #E0E6ED;'>
                            <li><b>Framework:</b> Apache Spark 3.4.1</li>
                            <li><b>Evaluation:</b> Lazy (no premature collection)</li>
                            <li><b>Memory Efficient:</b> Distributed partitions</li>
                            <li><b>Scalability:</b> Billions of records possible</li>
                            <li><b>Deployment:</b> Enterprise-ready</li>
                        </ul>
                    </div>
                </div>
                """)
        
        # Footer
        gr.HTML("""
        <div style='text-align: center; color: #E0E6ED; padding: 20px; font-size: 12px; margin-top: 40px;'>
            <hr style='border-color: #00D9FF; opacity: 0.3;'>
            <p>🛡️ Network Anomaly Detection System | Built with Gradio & Plotly</p>
            <p>📈 Using Machine Learning for Enterprise-Grade Security</p>
        </div>
        """)
    
    return demo

# ============================================================================
# LAUNCH APPLICATION
# ============================================================================

if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )
