#!/usr/bin/env python3
"""
Comprehensive VEC Simulation Test Runner
========================================

This script runs all models (DDPG, A2C, Random, FCFS) with all task ranges [50, 100, 150, 200]
and generates comprehensive reports and Excel comparison sheets.

Usage:
    python run_comprehensive_test.py

Features:
- Trains all models for all task ranges
- Runs comprehensive simulations
- Generates detailed reports
- Creates Excel comparison sheets
- Provides progress tracking
"""

import os
import sys
import time
import subprocess
from datetime import datetime
import json

def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*60)
    print(f"🚀 {title}")
    print("="*60)

def print_step(step, description):
    """Print a formatted step."""
    print(f"\n📋 Step {step}: {description}")
    print("-" * 40)

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_dependencies():
    """Check if all required dependencies are installed."""
    print_step(1, "Checking Dependencies")
    
    required_packages = [
        "numpy", "torch", "gymnasium", "matplotlib", 
        "tqdm", "seaborn", "pandas", "streamlit", 
        "plotly", "openpyxl"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package} - Missing")
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are installed")
    return True

def train_models():
    """Train all models for all task ranges."""
    print_step(2, "Training Models")
    
    # Train DDPG models
    print("\n🤖 Training DDPG models...")
    if not run_command("python train_model.py", "DDPG Training"):
        return False
    
    # Train A2C models
    print("\n🤖 Training A2C models...")
    if not run_command("python train_a2c.py", "A2C Training"):
        return False
    
    print("✅ All models trained successfully")
    return True

def run_simulations():
    """Run comprehensive simulations."""
    print_step(3, "Running Comprehensive Simulations")
    
    # Run main simulation script
    if not run_command("python main.py", "Comprehensive Simulation"):
        return False
    
    print("✅ All simulations completed successfully")
    return True

def generate_excel_report():
    """Generate Excel comparison report."""
    print_step(4, "Generating Excel Comparison Report")
    
    if not run_command("python excel_generator.py", "Excel Report Generation"):
        return False
    
    print("✅ Excel report generated successfully")
    return True

def check_results():
    """Check if results were generated properly."""
    print_step(5, "Verifying Results")
    
    results_dir = "results"
    if not os.path.exists(results_dir):
        print("❌ Results directory not found")
        return False
    
    # Check for report directories
    report_dirs = [d for d in os.listdir(results_dir) if d.startswith("report_")]
    if not report_dirs:
        print("❌ No simulation reports found")
        return False
    
    print(f"✅ Found {len(report_dirs)} simulation reports")
    
    # Check for Excel file
    excel_files = [f for f in os.listdir(results_dir) if f.endswith(".xlsx")]
    if not excel_files:
        print("⚠️  No Excel comparison file found")
    else:
        print(f"✅ Found {len(excel_files)} Excel comparison file(s)")
    
    # Display summary
    print("\n📊 Results Summary:")
    print(f"   • Simulation Reports: {len(report_dirs)}")
    print(f"   • Excel Files: {len(excel_files)}")
    print(f"   • Results Directory: {os.path.abspath(results_dir)}")
    
    return True

def display_usage_instructions():
    """Display instructions for using the results."""
    print_header("Usage Instructions")
    
    print("""
📊 Viewing Results:
   1. Dashboard: streamlit run dashboard.py
   2. Excel Report: Open the .xlsx file in results/ directory
   3. Individual Reports: Check results/report_*/ directories

📈 Dashboard Features:
   • Interactive model comparison
   • Performance visualizations
   • Export functionality
   • Filter by model and task range

📋 Excel Report Contains:
   • Summary Comparison Sheet
   • Performance Analysis
   • Offloading Distribution Analysis
   • Task Range Scalability Analysis
   • Charts and Visualizations

🔍 Key Metrics to Analyze:
   • Average Delay (lower is better)
   • Average Energy (lower is better)
   • Offloading Distribution (balanced is better)
   • Scalability across task ranges
""")

def main():
    """Main execution function."""
    start_time = time.time()
    
    print_header("VEC Simulation Comprehensive Test Suite")
    print(f"🕐 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n❌ Dependency check failed. Please install missing packages.")
        sys.exit(1)
    
    # Step 2: Train models
    if not train_models():
        print("\n❌ Model training failed.")
        sys.exit(1)
    
    # Step 3: Run simulations
    if not run_simulations():
        print("\n❌ Simulation execution failed.")
        sys.exit(1)
    
    # Step 4: Generate Excel report
    if not generate_excel_report():
        print("\n⚠️  Excel report generation failed, but continuing...")
    
    # Step 5: Verify results
    if not check_results():
        print("\n❌ Results verification failed.")
        sys.exit(1)
    
    # Calculate total time
    end_time = time.time()
    total_time = end_time - start_time
    
    print_header("Test Suite Completed Successfully!")
    print(f"⏱️  Total execution time: {total_time:.2f} seconds")
    print(f"🕐 Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Display usage instructions
    display_usage_instructions()
    
    print("\n🎉 All tests completed successfully!")
    print("📊 You can now view the results using the dashboard or Excel files.")

if __name__ == "__main__":
    main()
