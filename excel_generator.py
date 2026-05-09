import pandas as pd
import json
import os
from glob import glob
from datetime import datetime
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.chart import BarChart, Reference, LineChart
from openpyxl.chart.axis import DateAxis

class VECExcelGenerator:
    def __init__(self, results_dir="results"):
        self.results_dir = results_dir
        self.report_dirs = sorted(glob(os.path.join(results_dir, "report_*")))
        
    def load_all_reports(self):
        """Load all available reports."""
        reports = []
        for report_dir in self.report_dirs:
            try:
                with open(os.path.join(report_dir, "execution_report.json")) as f:
                    data = json.load(f)
                    data['report_path'] = report_dir
                    reports.append(data)
            except Exception as e:
                print(f"Warning: Could not load report {report_dir}: {e}")
        return reports
    
    def create_summary_sheet(self, wb, reports):
        """Create summary comparison sheet."""
        ws = wb.active
        ws.title = "Summary Comparison"
        
        # Headers
        headers = [
            "Model", "Tasks/Vehicle", "Total Tasks", "Avg Delay (s)", 
            "Avg Energy (J)", "Total Energy (J)", "Local %", "Edge %", 
            "Cloud %", "Timestamp"
        ]
        
        # Style headers
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_alignment = Alignment(horizontal="center", vertical="center")
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
        
        # Data rows
        for row, report in enumerate(reports, 2):
            sm = report.get("summary_statistics", {})
            scenario = report.get("scenario", {})
            
            ws.cell(row=row, column=1, value=report.get("approach", "unknown").upper())
            ws.cell(row=row, column=2, value=scenario.get("tasks_per_vehicle", "N/A"))
            ws.cell(row=row, column=3, value=sm.get("total_tasks", 0))
            ws.cell(row=row, column=4, value=round(sm.get("average_delay", 0), 3))
            ws.cell(row=row, column=5, value=round(sm.get("average_energy", 0), 3))
            ws.cell(row=row, column=6, value=round(sm.get("total_energy", 0), 1))
            
            offload_dist = sm.get("offloading_distribution", {})
            ws.cell(row=row, column=7, value=round(offload_dist.get("local", 0) * 100, 1))
            ws.cell(row=row, column=8, value=round(offload_dist.get("edge", 0) * 100, 1))
            ws.cell(row=row, column=9, value=round(offload_dist.get("cloud", 0) * 100, 1))
            ws.cell(row=row, column=10, value=report.get("execution_timestamp", "unknown"))
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 20)
            ws.column_dimensions[column_letter].width = adjusted_width
        
        # Add borders
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        for row in ws.iter_rows(min_row=1, max_row=len(reports)+1, min_col=1, max_col=len(headers)):
            for cell in row:
                cell.border = thin_border
    
    def create_performance_analysis_sheet(self, wb, reports):
        """Create detailed performance analysis sheet."""
        ws = wb.create_sheet("Performance Analysis")
        
        # Group data by model and task range
        model_data = {}
        for report in reports:
            model = report.get("approach", "unknown")
            tpv = report.get("scenario", {}).get("tasks_per_vehicle", "N/A")
            key = f"{model}_{tpv}"
            
            if key not in model_data:
                model_data[key] = {
                    "model": model,
                    "tpv": tpv,
                    "delays": [],
                    "energies": [],
                    "total_tasks": 0
                }
            
            sm = report.get("summary_statistics", {})
            model_data[key]["delays"].append(sm.get("average_delay", 0))
            model_data[key]["energies"].append(sm.get("average_energy", 0))
            model_data[key]["total_tasks"] += sm.get("total_tasks", 0)
        
        # Create performance comparison table
        headers = ["Model", "Tasks/Vehicle", "Avg Delay (s)", "Std Delay", 
                  "Avg Energy (J)", "Std Energy", "Total Tasks", "Performance Score"]
        
        # Style headers
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="8B4513", end_color="8B4513", fill_type="solid")
        header_alignment = Alignment(horizontal="center", vertical="center")
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
        
        # Calculate performance metrics
        row = 2
        for key, data in model_data.items():
            delays = np.array(data["delays"])
            energies = np.array(data["energies"])
            
            # Performance score (lower is better for delay and energy)
            avg_delay = np.mean(delays)
            avg_energy = np.mean(energies)
            performance_score = 1 / (avg_delay + avg_energy + 1e-6)  # Avoid division by zero
            
            ws.cell(row=row, column=1, value=data["model"].upper())
            ws.cell(row=row, column=2, value=data["tpv"])
            ws.cell(row=row, column=3, value=round(avg_delay, 3))
            ws.cell(row=row, column=4, value=round(np.std(delays), 3))
            ws.cell(row=row, column=5, value=round(avg_energy, 3))
            ws.cell(row=row, column=6, value=round(np.std(energies), 3))
            ws.cell(row=row, column=7, value=data["total_tasks"])
            ws.cell(row=row, column=8, value=round(performance_score, 3))
            row += 1
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 20)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def create_offloading_analysis_sheet(self, wb, reports):
        """Create offloading distribution analysis sheet."""
        ws = wb.create_sheet("Offloading Analysis")
        
        # Headers
        headers = ["Model", "Tasks/Vehicle", "Local %", "Edge %", "Cloud %", 
                  "Offloading Efficiency", "Load Balance Score"]
        
        # Style headers
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="228B22", end_color="228B22", fill_type="solid")
        header_alignment = Alignment(horizontal="center", vertical="center")
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
        
        # Data rows
        for row, report in enumerate(reports, 2):
            sm = report.get("summary_statistics", {})
            scenario = report.get("scenario", {})
            offload_dist = sm.get("offloading_distribution", {})
            
            local_pct = offload_dist.get("local", 0) * 100
            edge_pct = offload_dist.get("edge", 0) * 100
            cloud_pct = offload_dist.get("cloud", 0) * 100
            
            # Offloading efficiency (higher edge usage is better)
            offloading_efficiency = edge_pct + (cloud_pct * 0.5)  # Cloud is less efficient than edge
            
            # Load balance score (closer to 33.33% each is better)
            ideal_balance = 33.33
            load_balance_score = 100 - (abs(local_pct - ideal_balance) + 
                                      abs(edge_pct - ideal_balance) + 
                                      abs(cloud_pct - ideal_balance)) / 3
            
            ws.cell(row=row, column=1, value=report.get("approach", "unknown").upper())
            ws.cell(row=row, column=2, value=scenario.get("tasks_per_vehicle", "N/A"))
            ws.cell(row=row, column=3, value=round(local_pct, 1))
            ws.cell(row=row, column=4, value=round(edge_pct, 1))
            ws.cell(row=row, column=5, value=round(cloud_pct, 1))
            ws.cell(row=row, column=6, value=round(offloading_efficiency, 1))
            ws.cell(row=row, column=7, value=round(load_balance_score, 1))
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 20)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def create_task_range_analysis_sheet(self, wb, reports):
        """Create task range scalability analysis sheet."""
        ws = wb.create_sheet("Task Range Analysis")
        
        # Group by task range
        task_ranges = {}
        for report in reports:
            tpv = report.get("scenario", {}).get("tasks_per_vehicle", "N/A")
            if tpv not in task_ranges:
                task_ranges[tpv] = {}
            
            model = report.get("approach", "unknown")
            sm = report.get("summary_statistics", {})
            
            task_ranges[tpv][model] = {
                "avg_delay": sm.get("average_delay", 0),
                "avg_energy": sm.get("average_energy", 0),
                "total_tasks": sm.get("total_tasks", 0)
            }
        
        # Create scalability analysis
        headers = ["Task Range", "Model", "Avg Delay (s)", "Avg Energy (J)", 
                  "Total Tasks", "Scalability Score"]
        
        # Style headers
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="DC143C", end_color="DC143C", fill_type="solid")
        header_alignment = Alignment(horizontal="center", vertical="center")
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
        
        row = 2
        for tpv in sorted(task_ranges.keys()):
            for model, data in task_ranges[tpv].items():
                # Scalability score (higher is better - more tasks with reasonable performance)
                scalability_score = data["total_tasks"] / (data["avg_delay"] + data["avg_energy"] + 1e-6)
                
                ws.cell(row=row, column=1, value=tpv)
                ws.cell(row=row, column=2, value=model.upper())
                ws.cell(row=row, column=3, value=round(data["avg_delay"], 3))
                ws.cell(row=row, column=4, value=round(data["avg_energy"], 3))
                ws.cell(row=row, column=5, value=data["total_tasks"])
                ws.cell(row=row, column=6, value=round(scalability_score, 1))
                row += 1
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 20)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def create_charts_sheet(self, wb, reports):
        """Create charts and visualizations sheet."""
        ws = wb.create_sheet("Charts & Visualizations")
        
        # Prepare data for charts
        model_data = {}
        for report in reports:
            model = report.get("approach", "unknown")
            tpv = report.get("scenario", {}).get("tasks_per_vehicle", "N/A")
            sm = report.get("summary_statistics", {})
            
            if model not in model_data:
                model_data[model] = {"tpv": [], "delay": [], "energy": []}
            
            model_data[model]["tpv"].append(tpv)
            model_data[model]["delay"].append(sm.get("average_delay", 0))
            model_data[model]["energy"].append(sm.get("average_energy", 0))
        
        # Create performance comparison chart
        chart_data_start_row = 2
        chart_data_start_col = 1
        
        # Headers for chart data
        ws.cell(row=chart_data_start_row, column=chart_data_start_col, value="Task Range")
        ws.cell(row=chart_data_start_row, column=chart_data_start_col + 1, value="DDPG Delay")
        ws.cell(row=chart_data_start_row, column=chart_data_start_col + 2, value="A2C Delay")
        ws.cell(row=chart_data_start_row, column=chart_data_start_col + 3, value="Random Delay")
        ws.cell(row=chart_data_start_row, column=chart_data_start_col + 4, value="FCFS Delay")
        
        # Fill chart data
        task_ranges = [50, 100, 150, 200]
        for i, tpv in enumerate(task_ranges, chart_data_start_row + 1):
            ws.cell(row=i, column=chart_data_start_col, value=tpv)
            
            for j, model in enumerate(["ddpg", "a2c", "random", "fcfs"], 1):
                if model in model_data and tpv in model_data[model]["tpv"]:
                    idx = model_data[model]["tpv"].index(tpv)
                    delay = model_data[model]["delay"][idx]
                    ws.cell(row=i, column=chart_data_start_col + j, value=delay)
                else:
                    ws.cell(row=i, column=chart_data_start_col + j, value=0)
        
        # Create bar chart
        chart = BarChart()
        chart.title = "Average Delay Comparison by Task Range"
        chart.style = 10
        chart.y_axis.title = 'Average Delay (seconds)'
        chart.x_axis.title = 'Tasks per Vehicle'
        
        data = Reference(ws, min_col=chart_data_start_col + 1, min_row=chart_data_start_row, 
                        max_row=chart_data_start_row + len(task_ranges), 
                        max_col=chart_data_start_col + 4)
        cats = Reference(ws, min_col=chart_data_start_col, min_row=chart_data_start_row + 1, 
                        max_row=chart_data_start_row + len(task_ranges))
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        
        ws.add_chart(chart, f"G{chart_data_start_row}")
        
        # Add summary text
        ws.cell(row=1, column=1, value="VEC Simulation Performance Charts")
        ws.cell(row=1, column=1).font = Font(bold=True, size=16)
    
    def generate_excel_report(self, output_filename=None):
        """Generate comprehensive Excel report."""
        if output_filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"VEC_Simulation_Comparison_{timestamp}.xlsx"
        
        # Load all reports
        reports = self.load_all_reports()
        
        if not reports:
            print("No reports found to generate Excel file.")
            return None
        
        # Create workbook
        wb = Workbook()
        
        # Create sheets
        self.create_summary_sheet(wb, reports)
        self.create_performance_analysis_sheet(wb, reports)
        self.create_offloading_analysis_sheet(wb, reports)
        self.create_task_range_analysis_sheet(wb, reports)
        self.create_charts_sheet(wb, reports)
        
        # Save workbook
        output_path = os.path.join(self.results_dir, output_filename)
        wb.save(output_path)
        
        print(f"✅ Excel report generated: {output_path}")
        return output_path

def main():
    """Generate Excel comparison report."""
    generator = VECExcelGenerator()
    output_path = generator.generate_excel_report()
    
    if output_path:
        print(f"\n📊 Comprehensive Excel comparison report created!")
        print(f"📁 Location: {output_path}")
        print(f"📋 Contains: Summary, Performance Analysis, Offloading Analysis, Task Range Analysis, and Charts")

if __name__ == "__main__":
    main()
