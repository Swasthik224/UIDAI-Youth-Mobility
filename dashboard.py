import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import warnings
warnings.filterwarnings('ignore')

# PAGE CONFIG
st.set_page_config(
    page_title="UIDAI Youth Mobility Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

#  CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 2.5rem;
        font-weight: 400;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }youth_mobility_uidai
    .stAlert {
        border-radius: 10px;
    }
    .stDataFrame {
        border-radius: 10px;
    }
    .css-1d391kg {
        padding-top: 2rem;
    }
    .alert-critical { 
        color: #DC2626; 
        font-weight: bold;
        background-color: #FEE2E2;
        padding: 4px 8px;
        border-radius: 4px;
    }
    .alert-high { 
        color: #F59E0B; 
        font-weight: bold;
        background-color: #FEF3C7;
        padding: 4px 8px;
        border-radius: 4px;
    }
    .alert-medium { 
        color: #FBBF24; 
        font-weight: bold;
        background-color: #FEF3C7;
        padding: 4px 8px;
        border-radius: 4px;
    }
    .alert-low { 
        color: #10B981; 
        font-weight: bold;
        background-color: #D1FAE5;
        padding: 4px 8px;
        border-radius: 4px;
    }
    .section-header {
        font-size: 1.5rem;
        color: #1F2937;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #E5E7EB;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# SESSION STATE INITIALIZATION
# -------------------------------
if 'demo_mode' not in st.session_state:
    st.session_state.demo_mode = False
if 'threshold' not in st.session_state:
    st.session_state.threshold = 85

# -------------------------------
# HEADER
# -------------------------------
st.markdown('<h1 class="main-header"> UIDAI Youth Mobility & Pressure Analysis</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-driven insights on youth enrolment, mobility, and biometric pressure patterns</p>', unsafe_allow_html=True)

# LOAD DATA WITH CACHING & ERROR HANDLING

@st.cache_data(ttl=600, show_spinner="Loading analysis data...")
def load_analysis_data():
    """Load and preprocess analysis data with error handling"""
    try:
        district_df = pd.read_csv("final_district_analysis.csv")
        state_df = pd.read_csv("state_risk_summary.csv")
        
        # Basic validation
        if district_df.empty or state_df.empty:
            raise ValueError("Data files are empty")
        
        # Convert month_key to datetime
        district_df['month_date'] = pd.to_datetime(district_df['month_key'].astype(str) + '-01', errors='coerce')
        
        # Handle any missing dates
        if district_df['month_date'].isna().any():
            district_df = district_df.dropna(subset=['month_date'])
        
        # Add time-based features
        district_df['quarter'] = district_df['month_date'].dt.to_period('Q').astype(str)
        district_df['year'] = district_df['month_date'].dt.year
        district_df['month_name'] = district_df['month_date'].dt.strftime('%b %Y')
        
        # Ensure numeric columns
        numeric_cols = ['youth_pressure_index', 'predicted_pressure', 
                       'youth_enrolment', 'biometric_load', 'mobility_updates']
        for col in numeric_cols:
            if col in district_df.columns:
                district_df[col] = pd.to_numeric(district_df[col], errors='coerce')
        
        return district_df, state_df
    
    except FileNotFoundError:
        st.session_state.demo_mode = True
        return None, None
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.session_state.demo_mode = True
        return None, None

@st.cache_data(ttl=600)
def create_demo_data():
    """Create realistic demo data with Indian states and trends"""
    np.random.seed(42)
    
    # Indian states with realistic pressure patterns
    states_data = {
        'BIHAR': {'base_pressure': 85, 'trend': 0.05, 'districts': ['PATNA', 'GAYA', 'MUZAFFARPUR', 'BHAGALPUR', 'PURNIA']},
        'UTTAR PRADESH': {'base_pressure': 82, 'trend': 0.03, 'districts': ['LUCKNOW', 'KANPUR', 'VARANASI', 'AGRA', 'MEERUT']},
        'MAHARASHTRA': {'base_pressure': 78, 'trend': 0.02, 'districts': ['MUMBAI', 'PUNE', 'NAGPUR', 'THANE', 'NASHIK']},
        'WEST BENGAL': {'base_pressure': 76, 'trend': 0.04, 'districts': ['KOLKATA', 'HOWRAH', 'DARJEELING', 'ASANSOL', 'SILIGURI']},
        'RAJASTHAN': {'base_pressure': 75, 'trend': 0.01, 'districts': ['JAIPUR', 'JODHPUR', 'UDAIPUR', 'KOTA', 'AJMER']},
        'KERALA': {'base_pressure': 72, 'trend': -0.01, 'districts': ['THIRUVANANTHAPURAM', 'KOCHI', 'KOZHIKODE', 'THRISSUR', 'MALAPPURAM']},
        'TAMIL NADU': {'base_pressure': 70, 'trend': 0.02, 'districts': ['CHENNAI', 'COIMBATORE', 'MADURAI', 'TRICHY', 'SALEM']},
        'MADHYA PRADESH': {'base_pressure': 74, 'trend': 0.03, 'districts': ['BHOPAL', 'INDORE', 'JABALPUR', 'GWALIOR', 'UJJAIN']},
        'JHARKHAND': {'base_pressure': 79, 'trend': 0.04, 'districts': ['RANCHI', 'JAMSHEDPUR', 'DHANBAD', 'BOKARO', 'HAZARIBAGH']},
        'DELHI': {'base_pressure': 80, 'trend': 0.02, 'districts': ['NORTH DELHI', 'SOUTH DELHI', 'EAST DELHI', 'WEST DELHI', 'CENTRAL DELHI']},
        'KARNATAKA': {'base_pressure': 73, 'trend': 0.01, 'districts': ['BANGALORE', 'MYSORE', 'HUBLI', 'MANGALORE', 'BELGAUM']},
        'GUJARAT': {'base_pressure': 71, 'trend': 0.02, 'districts': ['AHMEDABAD', 'SURAT', 'VADODARA', 'RAJKOT', 'BHAVNAGAR']},
        'ANDHRA PRADESH': {'base_pressure': 69, 'trend': 0.01, 'districts': ['VISAKHAPATNAM', 'VIJAYAWADA', 'GUNTUR', 'NELLORE', 'KURNOOL']},
        'ODISHA': {'base_pressure': 72, 'trend': 0.03, 'districts': ['BHUBANESWAR', 'CUTTACK', 'ROURKELA', 'BERHAMPUR', 'SAMBALPUR']},
        'PUNJAB': {'base_pressure': 68, 'trend': 0.01, 'districts': ['CHANDIGARH', 'LUDHIANA', 'AMRITSAR', 'JALANDHAR', 'PATIALA']}
    }
    
    # Generate time series data
    months = pd.date_range('2022-01-01', '2023-12-01', freq='MS')
    demo_data = []
    
    for state, info in states_data.items():
        base_pressure = info['base_pressure']
        trend = info['trend']
        
        for district in info['districts']:
            for i, month in enumerate(months):
                # Add trend, seasonality, and noise
                month_trend = i * trend * 2
                seasonality = 5 * np.sin(2 * np.pi * i / 12)  # Yearly seasonality
                noise = np.random.normal(0, 2)
                
                current_pressure = base_pressure + month_trend + seasonality + noise
                predicted_pressure = current_pressure + np.random.normal(1, 3)  # Add some prediction variance
                
                # Ensure pressures are within bounds
                current_pressure = np.clip(current_pressure, 40, 98)
                predicted_pressure = np.clip(predicted_pressure, 45, 100)
                
                # Generate component metrics
                youth_enrolment = np.random.uniform(0.3, 0.9)
                biometric_load = np.random.uniform(0.2, 0.8)
                mobility_updates = np.random.uniform(0.4, 0.95)
                
                demo_data.append({
                    'state': state,
                    'district': district,
                    'month_key': month.strftime('%Y-%m'),
                    'month_date': month,
                    'month_name': month.strftime('%b %Y'),
                    'quarter': f"Q{(month.month-1)//3 + 1} {month.year}",
                    'year': month.year,
                    'youth_pressure_index': round(current_pressure, 1),
                    'predicted_pressure': round(predicted_pressure, 1),
                    'youth_enrolment': round(youth_enrolment, 3),
                    'biometric_load': round(biometric_load, 3),
                    'mobility_updates': round(mobility_updates, 3)
                })
    
    district_df = pd.DataFrame(demo_data)
    
    # Create state summary
    state_df = district_df.groupby('state').agg({
        'youth_pressure_index': 'mean',
        'predicted_pressure': 'mean',
        'district': 'nunique'
    }).round(2).reset_index()
    state_df.columns = ['state', 'avg_pressure', 'predicted_pressure', 'districts']
    
    return district_df, state_df
# DATA LOADING
if not st.session_state.demo_mode:
    district_df, state_df = load_analysis_data()
else:
    district_df, state_df = create_demo_data()

if district_df is None or state_df is None:
    district_df, state_df = create_demo_data()
    st.session_state.demo_mode = True

# SIDEBAR
with st.sidebar:
    st.header("🔍 Filters & Controls")
    
    # Mode indicator
    if st.session_state.demo_mode:
        st.info("📊 **Demo Mode**: Using simulated data")
    
    # State filter
    all_states = sorted(district_df['state'].unique())
    selected_states = st.multiselect(
        "Select States",
        options=all_states,
        default=all_states[:3] if len(all_states) > 3 else all_states,
        help="Select states to analyze"
    )
    
    # Date range filter
    min_date = district_df['month_date'].min()
    max_date = district_df['month_date'].max()
    
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=min_date,
            min_value=min_date,
            max_value=max_date
        )
    with col2:
        end_date = st.date_input(
            "End Date",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )
    
    # Pressure threshold
    st.session_state.threshold = st.slider(
        "Alert Threshold",
        min_value=50,
        max_value=95,
        value=85,
        step=5,
        help="Districts above this pressure will be flagged for attention"
    )
    
    # Advanced filters
    with st.expander("🔧 Advanced Filters"):
        min_pressure = st.slider(
            "Minimum Pressure",
            min_value=0,
            max_value=100,
            value=0,
            help="Filter districts by minimum pressure"
        )
        
        show_only_alerts = st.checkbox(
            "Show Only Alert Districts",
            value=False,
            help="Display only districts above alert threshold"
        )
    
    # Privacy & Info
    st.markdown("---")
    with st.expander(" Privacy & Compliance"):
        st.markdown("""
        **Data Governance & Privacy**
        - Aggregated & anonymized data only
        - Aadhaar Act Section 29 compliant
        - No PII or biometric data storage
        
        **Methodology**
        - Youth age: 15–29 years
        - Pressure Index: Composite metric (0-100)
        - ML predictions for advisory use
        
        **Coverage**
        - {} states
        - {} districts
        - {} month period
        """.format(
            district_df['state'].nunique(),
            district_df['district'].nunique(),
            district_df['month_date'].nunique()
        ))
    
    # Demo controls
    if st.session_state.demo_mode:
        with st.expander(" Demo Controls"):
            if st.button("Refresh Demo Data"):
                st.cache_data.clear()
                st.rerun()

# -------------------------------
# FILTER DATA
# -------------------------------
# Apply state filter
if selected_states:
    filtered_df = district_df[district_df['state'].isin(selected_states)].copy()
else:
    filtered_df = district_df.copy()

# Apply date filter
filtered_df = filtered_df[
    (filtered_df['month_date'] >= pd.Timestamp(start_date)) &
    (filtered_df['month_date'] <= pd.Timestamp(end_date))
]

# Apply pressure filter
filtered_df = filtered_df[filtered_df['predicted_pressure'] >= min_pressure]

# Apply alert filter
if show_only_alerts:
    filtered_df = filtered_df[filtered_df['predicted_pressure'] > st.session_state.threshold]

# -------------------------------
# KPI METRICS
# -------------------------------
st.markdown('<div class="section-header"> Performance Overview</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    total_states = filtered_df['state'].nunique()
    total_districts = filtered_df['district'].nunique()
    st.metric(
        "Coverage",
        f"{total_states} States",
        delta=f"{total_districts} Districts"
    )

with col2:
    avg_pressure = filtered_df['youth_pressure_index'].mean()
    pressure_std = filtered_df['youth_pressure_index'].std()
    st.metric(
        "Current Pressure",
        f"{avg_pressure:.1f}",
        delta=f"±{pressure_std:.1f} std",
        delta_color="off"
    )

with col3:
    pred_pressure = filtered_df['predicted_pressure'].mean()
    change = ((pred_pressure - avg_pressure) / avg_pressure * 100) if avg_pressure > 0 else 0
    change_color = "inverse" if change > 5 else "normal"
    st.metric(
        "Predicted Pressure",
        f"{pred_pressure:.1f}",
        delta=f"{change:+.1f}%",
        delta_color=change_color
    )

with col4:
    high_pressure_count = len(filtered_df[filtered_df['predicted_pressure'] > st.session_state.threshold])
    high_pressure_pct = (high_pressure_count / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
    st.metric(
        "Alert Districts",
        high_pressure_count,
        delta=f"{high_pressure_pct:.1f}%",
        delta_color="inverse"
    )

# -------------------------------
# VISUALIZATIONS
# -------------------------------
st.markdown('<div class="section-header"> Analysis & Insights</div>', unsafe_allow_html=True)

# Create tabs for different visualizations
viz_tab1, viz_tab2, viz_tab3, viz_tab4 = st.tabs([
    " State Comparison", 
    " Time Trends", 
    " Hotspot Analysis",
    " Data Summary"
])

with viz_tab1:
    # State comparison
    if not filtered_df.empty:
        # Calculate state averages
        state_avg = filtered_df.groupby('state').agg({
            'predicted_pressure': 'mean',
            'youth_pressure_index': 'mean',
            'district': 'count'
        }).round(2).reset_index()
        state_avg = state_avg.sort_values('predicted_pressure', ascending=False)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Top States by Predicted Pressure', 'Pressure Distribution'),
            horizontal_spacing=0.2
        )
        
        # Bar chart for top states
        top_states = state_avg.head(10)
        fig.add_trace(
            go.Bar(
                x=top_states['predicted_pressure'],
                y=top_states['state'],
                orientation='h',
                marker_color=px.colors.sequential.Reds[::-1],
                text=top_states['predicted_pressure'].round(1),
                textposition='auto',
                name='Predicted Pressure'
            ),
            row=1, col=1
        )
        
        # Histogram for pressure distribution
        fig.add_trace(
            go.Histogram(
                x=filtered_df['predicted_pressure'],
                nbinsx=20,
                marker_color='skyblue',
                name='District Distribution'
            ),
            row=1, col=2
        )
        
        # Add threshold line
        fig.add_vline(
            x=st.session_state.threshold,
            line_dash="dash",
            line_color="red",
            opacity=0.7,
            annotation_text=f"Alert Threshold ({st.session_state.threshold})",
            row=1, col=2
        )
        
        fig.update_layout(
            height=500,
            showlegend=False,
            xaxis_title="Pressure Index",
            yaxis_title="State",
            xaxis2_title="Pressure Index",
            yaxis2_title="Number of Districts"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data available for the selected filters")

with viz_tab2:
    # Time series analysis
    if not filtered_df.empty:
        # Prepare time series data
        time_series = filtered_df.groupby('month_date').agg({
            'youth_pressure_index': 'mean',
            'predicted_pressure': 'mean'
        }).reset_index()
        
        fig = go.Figure()
        
        # Add actual pressure line
        fig.add_trace(go.Scatter(
            x=time_series['month_date'],
            y=time_series['youth_pressure_index'],
            mode='lines+markers',
            name='Current Pressure',
            line=dict(color='blue', width=3),
            marker=dict(size=8)
        ))
        
        # Add predicted pressure line
        fig.add_trace(go.Scatter(
            x=time_series['month_date'],
            y=time_series['predicted_pressure'],
            mode='lines+markers',
            name='Predicted Pressure',
            line=dict(color='red', width=3, dash='dash'),
            marker=dict(size=8, symbol='diamond')
        ))
        
        # Add threshold area
        fig.add_hrect(
            y0=st.session_state.threshold,
            y1=100,
            fillcolor="red",
            opacity=0.1,
            line_width=0,
            annotation_text="High Pressure Zone",
            annotation_position="top left"
        )
        
        fig.update_layout(
            title="Pressure Trends Over Time",
            xaxis_title="Month",
            yaxis_title="Pressure Index",
            height=500,
            hovermode="x unified",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No time series data available")

with viz_tab3:
    # Heatmap and hotspot analysis
    if not filtered_df.empty and len(filtered_df) > 1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Pressure heatmap by state and quarter
            heatmap_data = filtered_df.pivot_table(
                index='state',
                columns='quarter',
                values='predicted_pressure',
                aggfunc='mean'
            ).fillna(0)
            
            if not heatmap_data.empty:
                fig = px.imshow(
                    heatmap_data,
                    title='Pressure Heatmap by State & Quarter',
                    color_continuous_scale='RdBu_r',
                    aspect='auto',
                    labels=dict(color="Pressure Index")
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Top high-pressure districts
            high_pressure_districts = filtered_df.nlargest(10, 'predicted_pressure')
            
            fig = go.Figure(data=[
                go.Bar(
                    x=high_pressure_districts['predicted_pressure'],
                    y=high_pressure_districts.apply(lambda x: f"{x['district']}, {x['state']}", axis=1),
                    orientation='h',
                    marker_color=px.colors.sequential.Reds[::-1],
                    text=high_pressure_districts['predicted_pressure'].round(1),
                    textposition='auto'
                )
            ])
            
            fig.update_layout(
                title='Top 10 High Pressure Districts',
                xaxis_title='Pressure Index',
                yaxis_title='District',
                height=500,
                yaxis=dict(autorange="reversed")
            )
            
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select multiple states and time periods for detailed analysis")

with viz_tab4:
    # Data summary and statistics
    if not filtered_df.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("** Pressure Statistics**")
            stats_df = pd.DataFrame({
                'Metric': ['Mean Pressure', 'Median Pressure', 'Std Deviation', 
                          'Min Pressure', 'Max Pressure', 'Alert Threshold'],
                'Value': [
                    f"{filtered_df['predicted_pressure'].mean():.2f}",
                    f"{filtered_df['predicted_pressure'].median():.2f}",
                    f"{filtered_df['predicted_pressure'].std():.2f}",
                    f"{filtered_df['predicted_pressure'].min():.2f}",
                    f"{filtered_df['predicted_pressure'].max():.2f}",
                    f"{st.session_state.threshold}"
                ]
            })
            st.dataframe(stats_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("** Component Analysis**")
            components = ['youth_enrolment', 'biometric_load', 'mobility_updates']
            component_stats = []
            for comp in components:
                if comp in filtered_df.columns:
                    component_stats.append({
                        'Component': comp.replace('_', ' ').title(),
                        'Mean': f"{filtered_df[comp].mean():.3f}",
                        'Impact': '40%' if 'enrolment' in comp else '30%'
                    })
            
            if component_stats:
                st.dataframe(pd.DataFrame(component_stats), use_container_width=True, hide_index=True)
        
        # Correlation matrix
        st.markdown("**🔗 Component Correlations**")
        numeric_cols = ['predicted_pressure', 'youth_enrolment', 'biometric_load', 'mobility_updates']
        numeric_cols = [col for col in numeric_cols if col in filtered_df.columns]
        
        if len(numeric_cols) > 1:
            corr_matrix = filtered_df[numeric_cols].corr().round(3)
            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                color_continuous_scale='RdBu',
                aspect='auto',
                title='Correlation Matrix'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# ALERTS MANAGEMENT
# -------------------------------
st.markdown('<div class="section-header"> Alert Management</div>', unsafe_allow_html=True)

# Generate alerts
alerts_df = filtered_df[filtered_df['predicted_pressure'] > st.session_state.threshold].copy()

if not alerts_df.empty:
    # Categorize alerts
    def get_alert_level(pressure, threshold):
        if pressure >= threshold + 10:
            return ("CRITICAL", "alert-critical")
        elif pressure >= threshold + 5:
            return ("HIGH", "alert-high")
        elif pressure >= threshold:
            return ("MEDIUM", "alert-medium")
        else:
            return ("LOW", "alert-low")
    
    alerts_df['alert_level'] = alerts_df['predicted_pressure'].apply(
        lambda x: get_alert_level(x, st.session_state.threshold)[0]
    )
    alerts_df['alert_class'] = alerts_df['predicted_pressure'].apply(
        lambda x: get_alert_level(x, st.session_state.threshold)[1]
    )
    
    # Summary metrics
    alert_summary = alerts_df['alert_level'].value_counts()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Alerts", len(alerts_df))
    with col2:
        st.metric("Critical", alert_summary.get('CRITICAL', 0))
    with col3:
        st.metric("High", alert_summary.get('HIGH', 0))
    
    # Display alerts with severity
    st.markdown("** Alert Details**")
    
    # Create a formatted display
    display_cols = ['state', 'district', 'month_name', 'predicted_pressure', 'alert_level']
    display_df = alerts_df[display_cols].copy()
    display_df = display_df.sort_values(['alert_level', 'predicted_pressure'], ascending=[False, False])
    
    # Add styling for alert levels
    def style_alert_level(val):
        if val == 'CRITICAL':
            return 'background-color: #FEE2E2; color: #DC2626; font-weight: bold'
        elif val == 'HIGH':
            return 'background-color: #FEF3C7; color: #F59E0B; font-weight: bold'
        elif val == 'MEDIUM':
            return 'background-color: #FEF3C7; color: #FBBF24; font-weight: bold'
        else:
            return ''
    
    styled_df = display_df.style.applymap(
        style_alert_level, 
        subset=['alert_level']
    )
    
    st.dataframe(styled_df, use_container_width=True, height=300)
    
    # Download alerts
    csv = alerts_df.to_csv(index=False)
    st.download_button(
        label=" Download Alert Report",
        data=csv,
        file_name=f"uidai_alerts_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        help="Download detailed alert information"
    )
    
else:
    st.success(f" No districts above {st.session_state.threshold} pressure threshold")

# -------------------------------
# DETAILED DATA VIEW
# -------------------------------
st.markdown('<div class="section-header">📍 Detailed Analysis</div>', unsafe_allow_html=True)

if not filtered_df.empty:
    # Data exploration options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        sort_by = st.selectbox(
            "Sort by",
            ['predicted_pressure', 'youth_pressure_index', 'district', 'state', 'month_date'],
            index=0
        )
    
    with col2:
        sort_order = st.selectbox(
            "Order",
            ['Descending', 'Ascending'],
            index=0
        )
    
    with col3:
        page_size = st.selectbox(
            "Rows per page",
            [10, 20, 50, 100],
            index=1
        )
    
    # Sort data
    ascending = sort_order == 'Ascending'
    sorted_df = filtered_df.sort_values(sort_by, ascending=ascending)
    
    # Pagination
    total_rows = len(sorted_df)
    total_pages = (total_rows + page_size - 1) // page_size
    
    if total_pages > 1:
        page = st.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1
        )
        start_idx = (page - 1) * page_size
        end_idx = min(page * page_size, total_rows)
        display_df = sorted_df.iloc[start_idx:end_idx]
    else:
        display_df = sorted_df
    
    # Display columns selection
    available_cols = ['state', 'district', 'month_name', 'quarter',
                     'youth_pressure_index', 'predicted_pressure',
                     'youth_enrolment', 'biometric_load', 'mobility_updates']
    
    selected_cols = st.multiselect(
        "Select columns to display",
        options=available_cols,
        default=available_cols[:7]
    )
    
    if selected_cols:
        # Display dataframe with selected columns
        st.dataframe(
            display_df[selected_cols].round(3),
            use_container_width=True,
            height=400
        )
        
        # Show summary
        st.caption(f"Showing {len(display_df)} of {total_rows} records")
        
        # Download button for current view
        csv_data = display_df[selected_cols].to_csv(index=False)
        st.download_button(
            label=" Download Current View",
            data=csv_data,
            file_name=f"uidai_view_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
else:
    st.info("No data available for the selected filters")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
footer_col1, footer_col2, footer_col3 = st.columns([2, 1, 1])

with footer_col1:
    st.markdown("""
    ** UIDAI Youth Mobility Analysis System**  
    *Version 2.0 | AI-powered governance analytics*
    """)

with footer_col2:
    st.markdown(f"""
    ** Last Updated**  
    {datetime.now().strftime('%d %b %Y %H:%M')}
    """)

with footer_col3:
    st.markdown("""
    ** Built for**  
    UIDAI Hackathon 2024
    """)

# -------------------------------
# PERFORMANCE METRICS (Hidden)
# -------------------------------
with st.sidebar:
    with st.expander(" System Info", expanded=False):
        st.caption(f"**Data Loaded:** {len(filtered_df):,} records")
        st.caption(f"**Memory Usage:** {filtered_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        st.caption(f"**Processing Time:** {datetime.now().strftime('%H:%M:%S')}")
        
        if st.button("Clear Cache"):
            st.cache_data.clear()
            st.success("Cache cleared!")
            st.rerun()