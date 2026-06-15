# 🚗 VEC-Optimizer: Intelligent Task Offloading for Vehicle Edge Computing using Reinforcement Learning

## Overview

VEC-Optimizer is a simulation and optimization framework for **Vehicle Edge Computing (VEC)** environments. The project implements intelligent task offloading strategies using **Deep Reinforcement Learning (DRL)** algorithms such as **DDPG (Deep Deterministic Policy Gradient)** and **A2C (Advantage Actor-Critic)**, along with traditional baselines (**Random** and **FCFS**) to optimize:

* Processing Delay (Latency)
* Energy Consumption
* Resource Utilization
* Task Distribution Efficiency

The framework simulates autonomous vehicle environments and studies how computational tasks can be intelligently distributed among:

* Local Vehicle Resources
* Edge Servers
* Cloud Servers

---

## Key Features

* 🤖 Multi-Algorithm Support

  * DDPG
  * A2C
  * Random Strategy
  * FCFS

* 🚗 Vehicle Edge Computing Simulation Environment

* 📊 Comprehensive Performance Analytics

* ⚡ Multi-Objective Optimization

  * Minimize Delay
  * Minimize Energy Consumption
  * Maximize Resource Utilization

* 📈 Interactive Streamlit Dashboard

* 📄 Professional Excel Reports and Charts

* 🔬 Scalability Analysis across Multiple Task Loads

---

## System Architecture

```text
Autonomous Vehicles
        ↓
Task Generation
        ↓
RL Environment
        ↓
Decision Agent (DDPG/A2C)
        ↓
┌───────────┬───────────┬───────────┐
│ Local     │ Edge      │ Cloud     │
│ Execution │ Execution │ Execution │
└───────────┴───────────┴───────────┘
        ↓
Performance Evaluation
```

---

## Project Structure

```text
VEC-Optimizer/
├── a2c_model/
├── ddpg_model/
├── environment/
├── results/
├── dashboard.py
├── main.py
├── train_model.py
├── train_a2c.py
├── excel_generator.py
├── run_comprehensive_test.py
└── requirements.txt
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/<username>/VEC-Optimizer.git
cd /path of project
```

### Create Virtual Environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Train DDPG Models

```bash
python train_model.py
```

### Train A2C Models

```bash
python train_a2c.py
```

### Run Simulations

```bash
python main.py
```

### Execute Complete Test Suite

```bash
python run_comprehensive_test.py
```

### Launch Dashboard

```bash
streamlit run dashboard.py
```

### Generate Excel Reports

```bash
python excel_generator.py
```

---

## Experimental Configuration

| Parameter          | Value             |
| ------------------ | ----------------- |
| Number of Vehicles | 10                |
| Tasks per Vehicle  | 50, 100, 150, 200 |
| Task Size          | 10 MB – 40 MB     |
| RL Algorithms      | DDPG, A2C         |
| Baselines          | Random, FCFS      |

---

## Performance Metrics

### Delay Analysis

* Average Processing Delay
* Task Completion Time

### Energy Analysis

* Average Energy Consumption
* Total Energy Consumption

### Resource Utilization

* Edge Server Utilization
* Bandwidth Utilization

### Offloading Distribution

* Local Execution Percentage
* Edge Execution Percentage
* Cloud Execution Percentage

### Scalability Analysis

* Performance across varying workloads.

---

## Dashboard Features

* Interactive Model Comparison
* Real-Time Performance Metrics
* Energy Consumption Visualization
* Task Distribution Analysis
* Cache Performance Metrics
* Vehicle Load Distribution
* CSV Export Functionality

---

## Research Contribution

This work demonstrates how Deep Reinforcement Learning can improve task offloading decisions in Vehicle Edge Computing environments by learning adaptive policies that balance:

* Latency
* Energy Consumption
* Computational Resources
* Dynamic Network Conditions

The framework provides a reproducible environment for evaluating intelligent offloading strategies for autonomous vehicle systems.

---

## Technologies Used

* Python
* PyTorch
* Streamlit
* Plotly
* Pandas
* NumPy
* OpenPyXL
* Reinforcement Learning
* Vehicle Edge Computing

---

## Future Work

* Multi-Agent Reinforcement Learning (MARL)
* Federated Learning Integration
* Real-Time Traffic Simulation
* Dynamic Edge Resource Allocation
* Integration with SUMO and CARLA Simulators

---

## License

This project is licensed under the MIT License.

---

## Citation

```bibtex
@software{vec_optimizer_2026,
  title={VEC-Optimizer: Intelligent Task Offloading for Vehicle Edge Computing using Reinforcement Learning},
  author={Raj Pratap Singh},
  year={2026},
  url={https://github.com/rajpratapsinghsisodiya75-alt/ICaT-VEC-RL}
}
}
```
