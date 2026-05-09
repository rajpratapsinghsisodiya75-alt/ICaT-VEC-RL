import os
import json
from train_model import create_environment
from ddpg_model.ddpg import DDPG
import numpy as np
from typing import Dict, List
import time
from datetime import datetime
from reporting import VECReporter
from a2c_model.a2c import A2C

def load_model(model_path: str) -> tuple[DDPG, Dict]:
    """Load trained DDPG model and environment parameters."""
    # Load environment parameters
    with open(os.path.join(model_path, "env_params.json"), "r") as f:
        env_params = json.load(f)
    
    # Create and load model
    model = DDPG(
        state_dim=env_params["state_dim"],
        action_dim=env_params["action_dim"]
    )
    model.load(os.path.join(model_path, "ddpg_best.pth"))
    
    return model, env_params

def get_offload_ratios(action: np.ndarray, vehicle_id: int, num_services: int) -> List[float]:
    """Extract offloading ratios for a specific vehicle."""
    # Calculate indices for the vehicle's actions
    start_idx = num_services + (vehicle_id * num_services)
    end_idx = start_idx + num_services
    
    # Get vehicle's offloading ratios
    oV = action[start_idx:end_idx]  # Edge offload ratios
    oE = action[-num_services:]  # Edge pool ratios
    
    # Calculate actual ratios
    edge_ratio = oV * (1.0 - oE)
    cloud_ratio = oV * oE
    local_ratio = 1.0 - oV
    
    return [local_ratio.mean(), edge_ratio.mean(), cloud_ratio.mean()]

def print_task_details(task_id: int, vehicle_id: int, size: float, delay: float, energy: float, offload_ratios: List[float]):
    """Print details of a task execution."""
    print("\n" + "="*50)
    print(f"🚗 Task {task_id:3d} | Vehicle {vehicle_id:2d}")
    print("-"*50)
    print(f"📦 Task Size:        {size:6.2f} MB")
    print(f"⏱️  Processing Time:  {delay:6.3f} s")
    print(f"⚡ Energy Used:      {energy:6.3f} J")
    print("\n📊 Offloading Distribution:")
    print(f"   • Local Execution: {offload_ratios[0]:6.2%}")
    print(f"   • Edge Execution:  {offload_ratios[1]:6.2%}")
    print(f"   • Edge Pool:       {offload_ratios[2]:6.2%}")
    print("="*50)

def main():
    # Fixed parameters for comprehensive testing
    num_vehicles = 10  # Fixed number of vehicles for consistent testing
    task_ranges = [50, 100, 150, 200]  # All task ranges to test
    approaches = ["ddpg", "random", "fcfs", "a2c"]
    
    print("🚀 Starting Comprehensive VEC Simulation Testing")
    print("="*60)
    print(f"Number of Vehicles: {num_vehicles}")
    print(f"Task Ranges: {task_ranges}")
    print(f"Models to Test: {approaches}")
    print("="*60)
    
    # Run all combinations
    for tpv in task_ranges:
        print(f"\n📊 Testing with {tpv} tasks per vehicle")
        print("-" * 40)
        
        for approach in approaches:
            print(f"\n🔄 Running {approach.upper()} model...")
            run_simulation(approach, num_vehicles, tpv)
    
def run_simulation(approach: str, num_vehicles: int, tpv: int):
    """Run simulation for a specific approach and task range."""
    # Helper: build env and action function for each approach
    def setup_for_approach(approach: str):
        env_local = create_environment(num_vehicles=num_vehicles, tasks_per_vehicle=tpv, task_size_min_mb=10.0, task_size_max_mb=40.0)
        if approach == "ddpg":
            model, _ = load_model("results")
            return env_local, (lambda s: model.select_action(s, add_noise=True))
        if approach == "random":
            return env_local, (lambda s: np.random.rand(env_local.action_space.shape[0]).astype(np.float32))
        if approach == "fcfs":
            def fcfs_action(state: np.ndarray) -> np.ndarray:
                action = np.zeros(env_local.action_space.shape[0], dtype=np.float32)
                per_edge = env_local.action_space.shape[0] // env_local.num_edge_servers
                for e in range(env_local.num_edge_servers):
                    base = e * per_edge
                    cE_len = env_local.num_services
                    oV_len = env_local.max_vehicles_per_edge * env_local.num_services
                    action[base + cE_len : base + cE_len + oV_len] = 0.1
                    action[base + cE_len + oV_len : base + per_edge] = 0.1
                return action
            return env_local, fcfs_action
        if approach == "a2c":
            a2c = A2C(
                state_dim=env_local.observation_space.shape[0],
                action_dim=env_local.action_space.shape[0],
            )
            # Try to load model specific to this task range, fallback to general model
            model_path = os.path.join("results", f"a2c_best_tpv{tpv}.pth")
            if not os.path.exists(model_path):
                model_path = os.path.join("results", "a2c_best.pth")
            a2c.load(model_path)
            return env_local, (lambda s: a2c.select_action(s))
        raise ValueError("Unknown approach")

    try:
        env, select_action = setup_for_approach(approach)
    except Exception as e:
        print(f"❌ Skipping {approach}: setup failed ({e})")
        return

    total_delay = 0.0
    total_energy = 0.0
    num_tasks = 0
    task_id = 0
    cache_hits = 0
    cache_misses = 0
    local_execs = 0
    edge_execs = 0
    cloud_execs = 0
    server_utils = [0.0] * env.num_edge_servers

    reporter = VECReporter(
        approach=approach,
        scenario={
            "tasks_per_vehicle": tpv,
            "num_vehicles": num_vehicles,
            "num_edge_servers": env.num_edge_servers,
            "task_size_range_mb": [10.0, 40.0]
        }
    )

    state, _ = env.reset()

    print(f"🚀 Starting VEC Simulation for approach: {approach.upper()}")
    print("="*50)
    print(f"Number of Vehicles: {num_vehicles}")
    print(f"Number of Edge Servers: {env.num_edge_servers}")
    print("="*50)

    try:
        while True:
            action = select_action(state)
            next_state, reward, done, _, info = env.step(action)

            total_delay += info["total_delay"]
            total_energy += info["total_energy"]
            num_tasks += info["num_tasks"]
            cache_hits += info["edge_cache_hits"]
            cache_misses += info["edge_cache_misses"]
            local_execs += info["local_executions"]
            edge_execs += info["edge_executions"]
            cloud_execs += info["cloud_executions"]

            for i, util in enumerate(info["server_utilization"]):
                server_utils[i] = max(server_utils[i], util)
                reporter.update_server_utilization(i, util, info["bandwidth_usage"][i])

            reporter.update_cache_metrics(info["edge_cache_hits"], info["edge_cache_misses"])

            if info["num_tasks"] > 0 and "tasks" in info:
                for t in info["tasks"]:
                    task_id += 1
                    vehicle_id = t["vehicle_id"]
                    offload_ratios = [
                        t["ratios"]["local"],
                        t["ratios"]["edge"],
                        t["ratios"]["cloud"]
                    ]
                    print_task_details(
                        task_id,
                        vehicle_id,
                        t["size_mb"],
                        t["delay_s"],
                        t["energy_j"],
                        offload_ratios
                    )
                    reporter.add_task(
                        task_id,
                        vehicle_id,
                        t["size_mb"],
                        t["delay_s"],
                        t["energy_j"],
                        offload_ratios
                    )

            if done:
                break

            state = next_state
            time.sleep(0.1)  # Reduced sleep time for faster execution

    except KeyboardInterrupt:
        print("\n\nSimulation interrupted by user")
    finally:
        print("\n📊 Generating performance reports and visualizations...")
        reporter.generate_graphs()
        reporter.generate_report()
        print(f"✅ Reports and visualizations saved to: {reporter.report_dir}")
        print(f"✅ Simulation completed for {approach.upper()} with {tpv} tasks per vehicle!\n")

if __name__ == "__main__":
    main() 