# VEC-Optimizer: Intelligent Task Offloading for Vehicle Edge Computing

## Overview
VEC-Optimizer is an advanced simulation and optimization framework for Vehicle Edge Computing (VEC) environments. It implements intelligent task offloading strategies using multiple algorithms (DDPG, A2C, Random, FCFS) to optimize processing time, energy consumption, and resource utilization in vehicular networks.

## Features
- **Multi-Algorithm Support**: DDPG, A2C, Random, and FCFS task offloading strategies
- **Comprehensive Testing**: Tests all models with task ranges [50, 100, 150, 200] tasks per vehicle
- **Intelligent Task Offloading**: Uses reinforcement learning for optimal task distribution
- **Multi-objective Optimization**: Balances processing time, energy consumption, and resource utilization
- **Advanced Dashboard**: Interactive, refined dashboard for monitoring system performance
- **Excel Integration**: Comprehensive Excel comparison sheets with charts and analysis
- **Flexible Architecture**: Supports various vehicle configurations and task scenarios
- **Performance Analytics**: Comprehensive metrics and visualization tools

## Project Structure
```
VEC-Optimizer/
├── a2c_model/            # A2C implementation
├── ddpg_model/           # DDPG implementation
├── environment/          # VEC simulation environment
├── results/              # Simulation results and reports
├── dashboard.py          # Interactive visualization dashboard
├── main.py              # Main simulation runner
├── train_model.py       # DDPG training script
├── train_a2c.py         # A2C training script
├── excel_generator.py   # Excel report generator
├── run_comprehensive_test.py  # Complete test suite runner
└── requirements.txt     # Project dependencies
```

## Installation

1. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start - Comprehensive Testing
Run all models with all task ranges and generate complete reports:
```bash
python run_comprehensive_test.py
```

### Individual Components

#### Training Models
```bash
# Train DDPG models for all task ranges
python train_model.py

# Train A2C models for all task ranges
python train_a2c.py
```

#### Running Simulations
```bash
# Run comprehensive simulations (all models, all task ranges)
python main.py
```

#### Viewing Results Dashboard
```bash
streamlit run dashboard.py
```

#### Generating Excel Reports
```bash
python excel_generator.py
```

## Dashboard Features
- **Interactive Model Comparison**: Compare all models side-by-side
- **Advanced Filtering**: Filter by model type and task range
- **Real-time Performance Monitoring**: Live metrics and visualizations
- **Task Distribution Visualization**: Comprehensive task analysis
- **Energy Consumption Analysis**: Detailed energy patterns
- **Cache Performance Metrics**: Cache hit rates and efficiency
- **Vehicle Load Distribution**: Load balancing analysis
- **Export Functionality**: Download results as CSV
- **Refined UI**: Clean, professional interface with tooltips and help

## Performance Metrics
- **Task Processing Time**: Average and distribution analysis
- **Energy Consumption**: Per-task and total energy analysis
- **Resource Utilization**: Server and bandwidth utilization
- **Offloading Distribution**:
  - Local Execution percentage
  - Edge Server Execution percentage
  - Cloud Execution percentage
- **Scalability Analysis**: Performance across different task loads
- **Model Comparison**: Side-by-side performance evaluation

## Excel Report Features
- **Summary Comparison Sheet**: Overview of all models and task ranges
- **Performance Analysis**: Detailed performance metrics with statistical analysis
- **Offloading Analysis**: Distribution and efficiency analysis
- **Task Range Analysis**: Scalability across different task loads
- **Charts and Visualizations**: Interactive charts and graphs
- **Professional Formatting**: Color-coded, formatted for presentation

## Requirements
- Python 3.8+
- PyTorch
- Streamlit
- Plotly
- Additional dependencies in requirements.txt

## Results
The system demonstrates effective task offloading with:
- Optimized processing times
- Reduced energy consumption
- Balanced resource utilization
- Adaptive task distribution based on network conditions

## Contributing
Contributions are welcome! Please feel free to submit pull requests.

## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Citation
If you use this work in your research, please cite:
```
@software{vec_optimizer,
  title = {VEC-Optimizer: Intelligent Task Offloading for Vehicle Edge Computing},
  year = {2024},
  author = {Your Name},
  url = {https://github.com/yourusername/vec-optimizer}
}
```

## Contact
For questions or feedback, please open an issue or contact [your contact information]. 