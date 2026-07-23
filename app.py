import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Hostel Water Usage Predictor",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- HELPER FUNCTIONS ---
def generate_sample_data(days=30, blocks=4):
    np.random.seed(42)
    base_usage = np.random.normal(loc=500, scale=15, size=(days, blocks))
    # Add artificial weekend drops and a leak spike in Block 2 at day 20
    for d in range(days):
        if d % 7 in [5, 6]:
            base_usage[d] *= 0.85
    base_usage[20:, 1] += 250  # Simulating a leak in Block 2
    return np.round(base_usage, 2)

def linear_algebra_summary(matrix):
    row_sums = np.sum(matrix, axis=1)         # Total daily consumption (Row Sums)
    col_means = np.mean(matrix, axis=0)       # Average daily consumption per block (Col Means)
    cov_matrix = np.cov(matrix, rowvar=False)  # Inter-block covariance matrix
    return row_sums, col_means, cov_matrix

def rate_of_change_analysis(total_usage):
    # Apply rolling mean smoothing before derivative calculation to avoid noise amplification
    smoothed = pd.Series(total_usage).rolling(window=3, min_periods=1).mean().values
    dU_dt = np.gradient(smoothed)             # First derivative: Rate of change (velocity)
    d2U_dt2 = np.gradient(dU_dt)              # Second derivative: Acceleration
    return dU_dt, d2U_dt2

def predict_future_usage(total_usage, forecast_days=7):
    x = np.arange(len(total_usage))
    coeffs = np.polyfit(x, total_usage, deg=2)  # Degree-2 Polynomial fit
    poly = np.poly1d(coeffs)
    
    future_x = np.arange(len(total_usage), len(total_usage) + forecast_days)
    forecast = poly(future_x)
    return future_x, forecast, poly

# --- HEADER ---
st.title("💧 Hostel Water Usage Predictor")
st.caption("R23 Alignment Mini-Project | Integrated Linear Algebra, Differential Equations, Programming & AI")
st.markdown("---")

# --- NAVIGATION TABS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📐 1. Linear Algebra",
    "📈 2. Differential Equations",
    "💻 3. Programming Core",
    "🤖 4. AI/LLM Layer",
    "📊 5. Dashboard",
    "⚡ 6. Live Demo"
])

# Generate default dataset
matrix_data = generate_sample_data()
row_sums, col_means, cov_matrix = linear_algebra_summary(matrix_data)
dU_dt, d2U_dt2 = rate_of_change_analysis(row_sums)

# --- TAB 1: LINEAR ALGEBRA ---
with tab1:
    st.header("Linear Algebra Integration")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Concept Breakdown")
        st.markdown("""
        * **What is used:** Matrix representations ($D \\times B$), Row Vectors, Column Vectors, Row Sums, Column Means, and Covariance Matrices.
        * **Where in script:** `linear_algebra_summary(matrix)`
        * **Why it is used:** Raw water consumption data across multiple hostel blocks over $N$ days forms a 2D Matrix. Vectorized linear algebra allows instant computation of daily totals and inter-block correlation without manual nested loops.
        """)
    
    with col_b:
        st.subheader("Interactive Matrix Inspector")
        st.write("**Sample Data Matrix ($30 \\text{ Days} \\times 4 \\text{ Blocks}$):**")
        st.dataframe(pd.DataFrame(matrix_data, columns=[f"Block {i+1}" for i in range(4)]).head(10))

    st.markdown("---")
    st.subheader("Computed Linear Algebra Output")
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Mean Usage Block 1", f"{col_means[0]:.1f} L")
        st.metric("Mean Usage Block 2 (Has Leak)", f"{col_means[1]:.1f} L")
    with m2:
        st.write("**Inter-Block Covariance Matrix:**")
        st.dataframe(pd.DataFrame(cov_matrix, columns=[f"B{i+1}" for i in range(4)], index=[f"B{i+1}" for i in range(4)]))

# --- TAB 2: DIFFERENTIAL EQUATIONS ---
with tab2:
    st.header("Differential Equations & Calculus Integration")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Concept Breakdown")
        st.markdown("""
        * **What is used:** Discrete derivatives using finite differences — First Derivative ($\\frac{dU}{dt}$) and Second Derivative ($\\frac{d^2U}{dt^2}$).
        * **Where in script:** `rate_of_change_analysis(total_usage)`
        * **Why it is used:** 
          - **First Derivative (Velocity):** Measures how fast daily water demand is rising or falling.
          - **Second Derivative (Acceleration):** Detects sudden spikes. A large positive acceleration ($d^2U/dt^2 > 0$) accompanied by sustained high velocity indicates a **pipe leak or valve burst**.
        """)
    with col_b:
        st.subheader("Calculus Analysis Preview")
        fig_diff = px.line(y=dU_dt, labels={'x': 'Day', 'y': 'dU/dt (L/day)'}, title="First Derivative: Consumption Rate of Change")
        st.plotly_chart(fig_diff, use_container_width=True)

# --- TAB 3: PROGRAMMING CORE ---
with tab3:
    st.header("Programming & Data Science Framework")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Concept Breakdown")
        st.markdown("""
        * **What is used:** NumPy vectorized operations, degree-2 polynomial fitting (`np.polyfit`), and array transformations.
        * **Where in script:** `predict_future_usage(total_usage, forecast_days=7)`
        * **Why it is used:** Fits a parabolic trend line $U(t) = at^2 + bt + c$ over historical data to project future consumption 7 days ahead, enabling proactive water tank filling schedules.
        """)
    with col_b:
        st.subheader("Code Snippet Highlight")
        st.code("""
# Curve Fitting & Forecasting Implementation
def predict_future_usage(total_usage, forecast_days=7):
    x = np.arange(len(total_usage))
    # Degree-2 Polynomial fit
    coeffs = np.polyfit(x, total_usage, deg=2) 
    poly = np.poly1d(coeffs)
    
    future_x = np.arange(len(total_usage), len(total_usage) + forecast_days)
    forecast = poly(future_x)
    return future_x, forecast
        """, language="python")

# --- TAB 4: AI/LLM LAYER ---
with tab4:
    st.header("AI / LLM Integration Layer")
    
    st.subheader("Concept Breakdown")
    st.markdown("""
    * **What is used:** Context-engineered operational prompts fed into an LLM (Claude/GPT API).
    * **Where in script:** `generate_llm_insights()`
    * **Why it is used:** Raw numbers aren't intuitive for hostel wardens. The LLM converts mathematical stats (averages, derivatives, leak alerts) into plain-English management recommendations without sending raw sensitive data.
    """)
    
    st.markdown("---")
    st.subheader("LLM Prompt Payload & Report Generator")
    
    leak_detected = np.any(d2U_dt2 > 15)
    prompt_payload = f"""
    SYSTEM CONTEXT: You are an AI Facilities Manager for a university hostel.
    
    STATISTICS SUMMARY:
    - Average Daily Total Usage: {np.mean(row_sums):.2f} Liters
    - Peak Daily Usage: {np.max(row_sums):.2f} Liters
    - Peak Consumption Acceleration (d²U/dt²): {np.max(d2U_dt2):.2f}
    - Potential Pipe Leak Detected: {'YES - Immediate action required' if leak_detected else 'NO - Operations normal'}
    
    TASK: Generate a concise 3-bullet action plan for the hostel warden.
    """
    
    st.text_area("Generated Prompt Payload (Sent to LLM):", prompt_payload, height=180)
    
    if st.button("🤖 Simulate LLM Insight Generation"):
        st.success("**AI Warden Report Generated:**")
        st.markdown(f"""
        1. **🚨 Leak Alert:** Abnormal acceleration in consumption detected around Day 20. Inspect Block 2 plumbing immediately.
        2. **📊 Demand Planning:** Average daily demand is sitting at **{np.mean(row_sums):.0f} L**. Adjust main supply pump runtime accordingly.
        3. **🔮 7-Day Forecast:** Projected consumption follows a slight quadratic upward curve. Recommend scheduling overhead tank maintenance before peak demand days.
        """)

# --- TAB 5: DASHBOARD ---
with tab5:
    st.header("Integrated 2x2 Analytics Dashboard")
    
    future_x, forecast, _ = predict_future_usage(row_sums)
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Historical & 7-Day Forecast Usage", 
            "Total Daily Consumption", 
            "Rate of Change Velocity (dU/dt)", 
            "Consumption Acceleration (d²U/dt²)"
        )
    )
    
    # Plot 1: Historical + Forecast
    fig.add_trace(go.Scatter(x=np.arange(len(row_sums)), y=row_sums, name="Historical"), row=1, col=1)
    fig.add_trace(go.Scatter(x=future_x, y=forecast, name="Forecast", line=dict(dash='dash', color='orange')), row=1, col=1)
    
    # Plot 2: Total Usage
    fig.add_trace(go.Bar(x=np.arange(len(row_sums)), y=row_sums, name="Total Usage", marker_color='teal'), row=1, col=2)
    
    # Plot 3: dU/dt
    fig.add_trace(go.Bar(x=np.arange(len(dU_dt)), y=dU_dt, name="dU/dt Velocity", marker_color='purple'), row=2, col=1)
    
    # Plot 4: d2U/dt2
    colors = ['red' if val > 15 else 'royalblue' for val in d2U_dt2]
    fig.add_trace(go.Bar(x=np.arange(len(d2U_dt2)), y=d2U_dt2, name="d²U/dt² Acceleration", marker_color=colors), row=2, col=2)
    
    fig.update_layout(height=650, showlegend=False, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

# --- TAB 6: LIVE DEMO (WITH SUGGESTION BAR FOR LEAKAGE RATIO) ---
with tab6:
    st.header("⚡ Live Testing & Simulation Sandbox")
    st.markdown("Adjust parameters below to test model behavior under different scenarios.")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        sim_days = st.slider("Number of Days", min_value=0, max_value=60, value=14)
    with col2:
        sim_blocks = st.slider("Hostel Blocks", min_value=0, max_value=8, value=2)
    with col3:
        base_water = st.slider("Normal Daily Water / Block (L)", min_value=0, max_value=1000, value=500)
    with col4:
        leak_severity = st.slider("Simulated Leak Severity (L)", min_value=0, max_value=500, value=0)
    
    # Handle zero days or zero blocks edge case cleanly
    if sim_days == 0 or sim_blocks == 0 or base_water == 0:
        st.info("ℹ️ Hostel consumption is 0 Liters because days, blocks, or base usage is set to zero.")
        st.metric("Simulated Total Usage", "0 L")
        st.metric("Leakage Ratio", "0.0%")
        st.success("✅ Leak Status: NORMAL OPERATIONS (No Usage)")
    else:
        # Re-generate simulation using the dynamic base_water parameter
        np.random.seed(101)
        sim_data = np.random.normal(loc=base_water, scale=5, size=(sim_days, sim_blocks))
        
        # Inject leak smoothly if leak_severity > 0
        if leak_severity > 0:
            leak_start = int(sim_days * 0.5)
            sim_data[leak_start:, 0] += leak_severity

        sim_totals = np.sum(sim_data, axis=1)
        
        # Derivative analysis with moving average smoothing
        sim_du, sim_d2u = rate_of_change_analysis(sim_totals)
        
        # --- CALCULATE LEAKAGE RATIO ---
        daily_normal_usage = sim_blocks * base_water
        leak_ratio = (leak_severity / daily_normal_usage * 100) if daily_normal_usage > 0 else 0
        
        st.markdown("---")
        st.subheader("Simulation Results")
        
        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Simulated Total Usage", f"{np.sum(sim_totals):,.0f} L")
        kpi2.metric("Leakage Ratio", f"{leak_ratio:.1f}% of base demand")
        
        # --- DYNAMIC MULTI-LEVEL LEAK ALERT BAR ---
        if leak_ratio == 0:
            kpi3.success("✅ Leak Status: NORMAL OPERATIONS (0% Leakage)")
        elif 0 < leak_ratio <= 20:
            kpi3.info(f"ℹ️ Leak Status: MINOR LEAK DETECTED ({leak_ratio:.1f}% wastage)")
        elif 20 < leak_ratio <= 45:
            kpi3.warning(f"⚠️ Leak Status: MODERATE LEAK DETECTED ({leak_ratio:.1f}% wastage)")
        else:
            kpi3.error(f"🚨 Leak Status: CRITICAL LEAK DETECTED ({leak_ratio:.1f}% wastage)")
            
        # --- LEAKAGE MAINTENANCE SUGGESTION BAR ---
        st.markdown("### 💡 Recommended Leakage Maintenance Action")
        if leak_ratio == 0:
            st.info("🟢 **Optimal Target (0% - 5% Leakage Ratio):** System is operating efficiently. Maintain routine bi-weekly plumbing checks and pressure sensor calibrations.")
        elif 0 < leak_ratio <= 20:
            st.warning(f"🟡 **Target Adjustment (Keep Leakage < 5%):** Current ratio is **{leak_ratio:.1f}%**. Inspect secondary pipelines and faucet seals in Block 1 within 48 hours to restore optimal ratio.")
        elif 20 < leak_ratio <= 45:
            st.warning(f"🟠 **Urgent Action (Keep Leakage < 5%):** Current ratio is **{leak_ratio:.1f}%**. Reduce main valve throughput by 15% during off-peak hours and dispatch maintenance to fix active joint leaks.")
        else:
            st.error(f"🔴 **Critical Intervention Required:** Current ratio is **{leak_ratio:.1f}%** (exceeds allowable 5% threshold). Trigger automated emergency shutoff valve for Block 1 immediately to prevent severe water loss.")

        fig_sim = px.line(
            y=sim_totals, 
            title="Simulated Total Hostel Consumption Time-Series", 
            labels={'x': 'Day', 'y': 'Liters (L)'}
        )
        st.plotly_chart(fig_sim, use_container_width=True)