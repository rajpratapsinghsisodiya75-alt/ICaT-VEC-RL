import json
import os
from glob import glob
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
TASK_RANGES = [50, 100, 150, 200]
RESULTS_DIR = "results"
REPORT_PATTERN = os.path.join(RESULTS_DIR, "report_*")

st.set_page_config(
    page_title="VEC Simulation Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_report_data(report_dir: str) -> dict:
    """Load report data from the specified directory."""
    with open(
        os.path.join(report_dir, "execution_report.json"),
        encoding="utf-8"
    ) as f:
        return json.load(f)

def create_offloading_pie_chart(report_data):
    """Create a pie chart of offloading distribution."""
    offload_dist = report_data["summary_statistics"]["offloading_distribution"]
    fig = go.Figure(data=[go.Pie(
        labels=["Local", "Edge", "Cloud"],
        values=[offload_dist["local"], offload_dist["edge"], offload_dist["cloud"]],
        hole=.3
    )])
    fig.update_layout(title="Task Offloading Distribution")
    return fig

def format_report_name(report_path: str) -> str:
    """Return the report folder name from its full path."""
    return os.path.basename(report_path)

def summarize(report: dict) -> dict:
    """Extract summary metrics from a simulation report."""

    summary = report.get("summary_statistics", {})
    scenario = report.get("scenario") or {}

    return {
        "approach": report.get("approach", "unknown"),
        "tasks": summary.get("total_tasks", 0),
        "avg_delay": summary.get("average_delay", float("nan")),
        "avg_energy": summary.get("average_energy", float("nan")),
        "total_energy": summary.get("total_energy", float("nan")),
        "tpv": scenario.get("tasks_per_vehicle"),
    }
def main():
    st.title("🚗 VEC Simulation Dashboard")
    st.markdown("### Comprehensive Performance Analysis for Vehicle Edge Computing")
    
    # Sidebar for controls
    st.sidebar.title("🎛️ Dashboard Controls")
    st.sidebar.markdown("---")
    
    report_dirs = sorted(glob("results/report_*"))
    
    if not report_dirs:
        st.error("❌ No simulation reports found. Please run the simulation first!")
        st.info("💡 Run `python main.py` to generate simulation results")
        return
    
    # Extract metadata from reports
    meta = []
    for rp in report_dirs:
        try:
            d = load_report_data(rp)
            meta.append({
                "path": rp,
                "approach": d.get("approach", "unknown"),
                "tpv": (d.get("scenario") or {}).get("tasks_per_vehicle"),
                "timestamp": d.get("execution_timestamp", "unknown")
            })
        except Exception:
            continue
    
    # Display summary statistics
    st.sidebar.markdown("### 📊 Summary")
    st.sidebar.metric("Total Reports", len(report_dirs))
    approaches = sorted({m["approach"] for m in meta})
    tpvs = sorted({m["tpv"] for m in meta if m["tpv"] is not None})
    st.sidebar.metric("Models Tested", len(approaches))
    st.sidebar.metric("Task Ranges", len(tpvs))
    
    st.sidebar.markdown("---")
    
    # Filters
    st.sidebar.markdown("### 🔍 Filters")
    sel_approaches = st.sidebar.multiselect(
        "Select Models", 
        approaches, 
        default=approaches,
        help="Choose which models to include in analysis"
    )
    sel_tpvs = st.sidebar.multiselect(
        "Select Task Ranges", 
        tpvs, 
        default=tpvs,
        help="Choose which task ranges to include"
    )
    
    # Filter reports based on selection
    filtered = [m["path"] for m in meta if m["approach"] in sel_approaches and (m["tpv"] in sel_tpvs or len(sel_tpvs)==0)]
    
    st.sidebar.markdown("---")
    
    # Comparison mode
    compare_mode = st.sidebar.checkbox("📈 Comparison Mode", value=True, help="Enable to compare multiple models")
    
    if compare_mode:
        compare_reports = st.sidebar.multiselect(
            "Select Reports to Compare", 
            filtered or report_dirs, 
            default=(filtered[:4] if filtered else []),
            help="Choose up to 4 reports for detailed comparison"
        )
    else:
        selected_report = st.sidebar.selectbox(
            "Select Single Report", 
            filtered or report_dirs, 
            format_func=format_report_name,
            help="Choose a single report for detailed analysis"
        )
        compare_reports = [selected_report]
    
    try:
        if compare_mode and compare_reports:
            # Comparison view
            st.markdown("## 📊 Model Comparison Analysis")
            
            # Load all selected reports
            comparison_data = []
            for report_path in compare_reports:
                try:
                    data = load_report_data(report_path)
                    comparison_data.append(data)
                except Exception as e:
                    st.warning(f"Could not load report {report_path}: {e}")
            
            if comparison_data:
                # Create comparison table
                rows = []
                for data in comparison_data:
                    sm = data.get("summary_statistics", {})
                    scenario = data.get("scenario", {})
                    rows.append({
                        "Model": data.get("approach", "unknown").upper(),
                        "Tasks/Vehicle": scenario.get("tasks_per_vehicle", "N/A"),
                        "Total Tasks": sm.get("total_tasks", 0),
                        "Avg Delay (s)": f"{sm.get('average_delay', 0):.3f}",
                        "Avg Energy (J)": f"{sm.get('average_energy', 0):.3f}",
                        "Total Energy (J)": f"{sm.get('total_energy', 0):.1f}",
                        "Local %": f"{sm.get('offloading_distribution', {}).get('local', 0)*100:.1f}%",
                        "Edge %": f"{sm.get('offloading_distribution', {}).get('edge', 0)*100:.1f}%",
                        "Cloud %": f"{sm.get('offloading_distribution', {}).get('cloud', 0)*100:.1f}%"
                    })
                
                df_comparison = pd.DataFrame(rows)
                st.dataframe(df_comparison, use_container_width=True)
                
                # Performance charts
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("📈 Average Delay Comparison")
                    delay_data = df_comparison.set_index("Model")["Avg Delay (s)"].astype(float)
                    st.bar_chart(delay_data)
                
                with col2:
                    st.subheader("⚡ Average Energy Comparison")
                    energy_data = df_comparison.set_index("Model")["Avg Energy (J)"].astype(float)
                    st.bar_chart(energy_data)
                
                # Offloading distribution comparison
                st.subheader("🔄 Offloading Distribution Comparison")
                offload_cols = ["Local %", "Edge %", "Cloud %"]
                offload_data = df_comparison.set_index("Model")[offload_cols]
                # Convert percentage strings to float
                for col in offload_cols:
                    offload_data[col] = offload_data[col].str.rstrip('%').astype(float)
                st.bar_chart(offload_data)
                
                # DDPG-specific analysis in comparison mode
                ddpg_comparison = df_comparison[df_comparison["Model"].str.contains("DDPG", case=False, na=False)]
                if not ddpg_comparison.empty:
                    st.markdown("---")
                    st.subheader("🤖 DDPG Model Deep Dive")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("##### 📊 DDPG Performance by Task Range")
                        ddpg_task_range = ddpg_comparison.set_index("Tasks/Vehicle")[["Avg Delay (s)", "Avg Energy (J)"]].astype(float)
                        st.bar_chart(ddpg_task_range)
                    
                    with col2:
                        st.markdown("##### 🎯 DDPG vs Other Models")
                        # Compare DDPG with best performing other models
                        other_models = df_comparison[~df_comparison["Model"].str.contains("DDPG", case=False, na=False)]
                        if not other_models.empty:
                            # Find best performing model in each category
                            best_delay_model = other_models.loc[other_models["Avg Delay (s)"].astype(float).idxmin()]
                            best_energy_model = other_models.loc[other_models["Avg Energy (J)"].astype(float).idxmin()]
                            
                            comparison_data = {
                                "Model": ["DDPG", f"Best Delay ({best_delay_model['Model']})", f"Best Energy ({best_energy_model['Model']})"],
                                "Avg Delay": [ddpg_comparison["Avg Delay (s)"].iloc[0], best_delay_model["Avg Delay (s)"], best_energy_model["Avg Delay (s)"]],
                                "Avg Energy": [ddpg_comparison["Avg Energy (J)"].iloc[0], best_delay_model["Avg Energy (J)"], best_energy_model["Avg Energy (J)"]]
                            }
                            
                            st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)
            
        else:
            # Single report view
            if compare_reports:
                report_data = load_report_data(compare_reports[0])
                
                # Display summary metrics in a nice grid
                st.markdown("## 📊 Performance Summary")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric(
                        "📦 Total Tasks",
                        report_data["summary_statistics"]["total_tasks"],
                        help="Total number of tasks processed"
                    )
                with col2:
                    st.metric(
                        "⏱️ Avg Processing Time",
                        f"{report_data['summary_statistics']['average_delay']:.3f}s",
                        help="Average time to process a task"
                    )
                with col3:
                    st.metric(
                        "⚡ Avg Energy/Task",
                        f"{report_data['summary_statistics']['average_energy']:.3f}J",
                        help="Average energy consumption per task"
                    )
                with col4:
                    st.metric(
                        "🔋 Total Energy",
                        f"{report_data['summary_statistics']['total_energy']:.1f}J",
                        help="Total energy consumption"
                    )
        
        # Create tabs for different visualizations
        if not compare_mode:
            tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Performance", "⚡ Energy", "💾 Cache", "🤖 DDPG Analysis", "📋 Details"])
            
            with tab1:
                st.markdown("### 📈 Performance Analysis")
                col1, col2 = st.columns(2)
                with col1:
                    if os.path.exists(f"{compare_reports[0]}/task_processing_dist.png"):
                        st.image(f"{compare_reports[0]}/task_processing_dist.png", caption="Task Processing Time Distribution")
                    else:
                        st.warning("Task processing distribution plot not available")
                with col2:
                    st.plotly_chart(create_offloading_pie_chart(report_data), use_container_width=True)
                
                if os.path.exists(f"{compare_reports[0]}/performance_trends.png"):
                    st.image(f"{compare_reports[0]}/performance_trends.png", caption="Performance Trends Over Time")
                else:
                    st.warning("Performance trends plot not available")
            
            with tab2:
                st.markdown("### ⚡ Energy Analysis")
                col1, col2 = st.columns(2)
                with col1:
                    if os.path.exists(f"{compare_reports[0]}/energy_pattern.png"):
                        st.image(f"{compare_reports[0]}/energy_pattern.png", caption="Energy vs Task Size Pattern")
                    else:
                        st.warning("Energy pattern plot not available")
                with col2:
                    try:
                        energy_metrics = report_data["performance_metrics"]["energy"]
                        fig = go.Figure()
                        fig.add_trace(go.Indicator(
                            mode="gauge+number",
                            value=report_data["summary_statistics"]["average_energy"],
                            title={'text': "Average Energy Consumption (J)"},
                            gauge={
                                'axis': {'range': [energy_metrics['min'], energy_metrics['max']]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [energy_metrics['min'], energy_metrics['min'] + (energy_metrics['max'] - energy_metrics['min']) * 0.5], 'color': "lightgray"},
                                    {'range': [energy_metrics['min'] + (energy_metrics['max'] - energy_metrics['min']) * 0.5, energy_metrics['max']], 'color': "gray"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': energy_metrics['max'] * 0.8
                                }
                            }
                        ))
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                    except KeyError:
                        st.warning("Energy metrics not available")
            
            with tab3:
                st.markdown("### 💾 Cache & Load Analysis")
                col1, col2 = st.columns(2)
                with col1:
                    if os.path.exists(f"{compare_reports[0]}/cache_performance.png"):
                        st.image(f"{compare_reports[0]}/cache_performance.png", caption="Cache Hit Rate Performance")
                    else:
                        st.warning("Cache performance plot not available")
                with col2:
                    if os.path.exists(f"{compare_reports[0]}/vehicle_loads.png"):
                        st.image(f"{compare_reports[0]}/vehicle_loads.png", caption="Task Distribution Across Vehicles")
                    else:
                        st.warning("Vehicle loads plot not available")
            
            with tab4:
                st.markdown("### 🤖 DDPG Model Analysis")
                
                # Filter DDPG reports
                ddpg_reports = [rp for rp in report_dirs if "ddpg" in rp.lower()]
                
                if ddpg_reports:
                    st.success(f"Found {len(ddpg_reports)} DDPG simulation reports")
                    
                    # DDPG Performance Summary
                    st.markdown("#### 📊 DDPG Performance Summary")
                    
                    ddpg_data = []
                    for report_path in ddpg_reports:
                        try:
                            data = load_report_data(report_path)
                            scenario = data.get("scenario", {})
                            sm = data.get("summary_statistics", {})
                            
                            ddpg_data.append({
                                "Task Range": scenario.get("tasks_per_vehicle", "N/A"),
                                "Total Tasks": sm.get("total_tasks", 0),
                                "Avg Delay (s)": f"{sm.get('average_delay', 0):.3f}",
                                "Avg Energy (J)": f"{sm.get('average_energy', 0):.3f}",
                                "Total Energy (J)": f"{sm.get('total_energy', 0):.1f}",
                                "Local %": f"{sm.get('offloading_distribution', {}).get('local', 0)*100:.1f}%",
                                "Edge %": f"{sm.get('offloading_distribution', {}).get('edge', 0)*100:.1f}%",
                                "Cloud %": f"{sm.get('offloading_distribution', {}).get('cloud', 0)*100:.1f}%",
                                "Timestamp": data.get("execution_timestamp", "unknown")
                            })
                        except Exception as e:
                            st.warning(f"Could not load DDPG report {report_path}: {e}")
                    
                    if ddpg_data:
                        df_ddpg = pd.DataFrame(ddpg_data)
                        st.dataframe(df_ddpg, use_container_width=True)
                        
                        # DDPG Performance Charts
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("##### 📈 DDPG Delay vs Task Range")
                            delay_chart_data = df_ddpg.set_index("Task Range")["Avg Delay (s)"].astype(float)
                            st.bar_chart(delay_chart_data)
                        
                        with col2:
                            st.markdown("##### ⚡ DDPG Energy vs Task Range")
                            energy_chart_data = df_ddpg.set_index("Task Range")["Avg Energy (J)"].astype(float)
                            st.bar_chart(energy_chart_data)
                        
                        # DDPG Offloading Distribution
                        st.markdown("##### 🔄 DDPG Offloading Distribution")
                        offload_cols = ["Local %", "Edge %", "Cloud %"]
                        offload_data = df_ddpg.set_index("Task Range")[offload_cols]
                        # Convert percentage strings to float
                        for col in offload_cols:
                            offload_data[col] = offload_data[col].str.rstrip('%').astype(float)
                        st.bar_chart(offload_data)
                        
                        # DDPG Model Files Status
                        st.markdown("##### 🗂️ DDPG Model Files")
                        model_files = []
                        for tpv in [50, 100, 150, 200]:
                            model_path = f"results/ddpg_best_tpv{tpv}.pth"
                            if os.path.exists(model_path):
                                model_files.append({"Task Range": tpv, "Status": "✅ Trained", "File": f"ddpg_best_tpv{tpv}.pth"})
                            else:
                                model_files.append({"Task Range": tpv, "Status": "❌ Not Found", "File": "Missing"})
                        
                        df_models = pd.DataFrame(model_files)
                        st.dataframe(df_models, use_container_width=True)
                        
                        # DDPG Training Metrics (if available)
                        st.markdown("##### 📈 DDPG Training Metrics")
                        
                        # Check for training plots
                        training_plots = [
                            "delay_per_episode.png",
                            "energy_per_episode.png", 
                            "density_effect.png",
                            "cache_decisions.png",
                            "size_vs_delay.png",
                            "additional_metrics.png"
                        ]
                        
                        plot_cols = st.columns(2)
                        plot_idx = 0
                        
                        for plot in training_plots:
                            plot_path = f"results/{plot}"
                            if os.path.exists(plot_path):
                                with plot_cols[plot_idx % 2]:
                                    st.image(plot_path, caption=f"DDPG {plot.replace('_', ' ').replace('.png', '')}")
                                plot_idx += 1
                        
                        if plot_idx == 0:
                            st.info("No DDPG training plots found. Train the model first to see training metrics.")
                        
                        # DDPG Recommendations
                        st.markdown("##### 💡 DDPG Performance Insights")
                        
                        if len(ddpg_data) > 1:
                            # Analyze performance trends
                            delays = [float(d["Avg Delay (s)"]) for d in ddpg_data]
                            energies = [float(d["Avg Energy (J)"]) for d in ddpg_data]
                            task_ranges = [int(d["Task Range"]) for d in ddpg_data]
                            
                            best_delay_idx = delays.index(min(delays))
                            best_energy_idx = energies.index(min(energies))
                            
                            st.success(f"🎯 **Best Performance:**")
                            st.write(f"   • Lowest Delay: {task_ranges[best_delay_idx]} tasks/vehicle ({delays[best_delay_idx]:.3f}s)")
                            st.write(f"   • Lowest Energy: {task_ranges[best_energy_idx]} tasks/vehicle ({energies[best_energy_idx]:.3f}J)")
                            
                            # Scalability analysis
                            if len(task_ranges) >= 2:
                                delay_scaling = (delays[-1] - delays[0]) / (task_ranges[-1] - task_ranges[0])
                                energy_scaling = (energies[-1] - energies[0]) / (task_ranges[-1] - task_ranges[0])
                                
                                st.info(f"📊 **Scalability:**")
                                st.write(f"   • Delay scaling: {delay_scaling:.3f}s per task increase")
                                st.write(f"   • Energy scaling: {energy_scaling:.3f}J per task increase")
                else:
                    st.warning("❌ No DDPG simulation reports found!")
                    st.markdown("""
                    **To generate DDPG reports:**
                    
                    1. **Train DDPG models first:**
                       ```bash
                       python train_model.py
                       ```
                    
                    2. **Run simulations:**
                       ```bash
                       python main.py
                       ```
                    
                    3. **Or run the complete test suite:**
                       ```bash
                       python run_comprehensive_test.py
                       ```
                    """)
                    
                    # Check if DDPG model files exist
                    st.markdown("#### 🔍 DDPG Model Status Check")
                    model_status = []
                    for tpv in [50, 100, 150, 200]:
                        model_path = f"results/ddpg_best_tpv{tpv}.pth"
                        if os.path.exists(model_path):
                            model_status.append({"Task Range": tpv, "Status": "✅ Model File Exists", "Path": model_path})
                        else:
                            model_status.append({"Task Range": tpv, "Status": "❌ Model File Missing", "Path": "Not found"})
                    
                    df_status = pd.DataFrame(model_status)
                    st.dataframe(df_status, use_container_width=True)
            
            with tab5:
                st.markdown("### 📋 Detailed Statistics")
                st.json(report_data)
        
        # Add export functionality
        st.markdown("---")
        st.markdown("### 📤 Export Results")
        
        if compare_mode and comparison_data:
            # Create comprehensive comparison DataFrame
            export_data = []
            for data in comparison_data:
                sm = data.get("summary_statistics", {})
                scenario = data.get("scenario", {})
                export_data.append({
                    "Model": data.get("approach", "unknown").upper(),
                    "Tasks_Per_Vehicle": scenario.get("tasks_per_vehicle", "N/A"),
                    "Total_Tasks": sm.get("total_tasks", 0),
                    "Average_Delay_s": sm.get("average_delay", 0),
                    "Average_Energy_J": sm.get("average_energy", 0),
                    "Total_Energy_J": sm.get("total_energy", 0),
                    "Local_Execution_%": sm.get('offloading_distribution', {}).get('local', 0) * 100,
                    "Edge_Execution_%": sm.get('offloading_distribution', {}).get('edge', 0) * 100,
                    "Cloud_Execution_%": sm.get('offloading_distribution', {}).get('cloud', 0) * 100,
                    "Timestamp": data.get("execution_timestamp", "unknown")
                })
            
            export_df = pd.DataFrame(export_data)
            
            # Convert to CSV
            csv = export_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Comparison Results as CSV",
                data=csv,
                file_name=f"vec_simulation_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    except Exception as e:
        st.error(f"Error loading report data: {str(e)}")
        st.error("Please make sure the report files are in the correct format.")

if __name__ == "__main__":
    main() 
