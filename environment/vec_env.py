import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import random

@dataclass
class Task:
    id: int
    size: float  # in MB
    deadline: float  # in seconds
    compute_intensity: float  # cycles/bit
    service_id: int  # ID of the required service program

@dataclass
class Vehicle:
    id: int
    position: Tuple[float, float]
    storage_capacity: float  # MB
    cpu_freq: float  # cycles/s
    cached_services: List[int]  # List of cached service IDs
    bandwidth: float  # Allocated bandwidth
    sinr: float  # Signal-to-Interference-plus-Noise Ratio

@dataclass
class EdgeServer:
    id: int
    position: Tuple[float, float]
    range: float  # meters
    bandwidth: float  # MHz
    storage_capacity: float  # MB
    cpu_freq: float  # cycles/s
    cached_services: List[int]
    current_load: float  # percentage of capacity in use
    vehicles: List[int]  # List of vehicle IDs in range

class VECEnvironment(gym.Env):
    def __init__(
        self,
        num_vehicles: int,
        num_edge_servers: int,
        vehicle_params: Dict,
        edge_params: Dict,
        task_params: Dict,
        network_params: Dict,
        simulation_params: Dict,
        area_size: Tuple[float, float] = (1000.0, 1000.0)
    ):
        super().__init__()
        
        # Store parameters
        self.num_vehicles = num_vehicles
        self.num_edge_servers = num_edge_servers
        self.vehicle_params = vehicle_params
        self.edge_params = edge_params
        self.task_params = task_params
        self.network_params = network_params
        self.simulation_params = simulation_params
        self.area_size = area_size
        
        # Dynamic task generation controls
        # tasks_per_vehicle: total tasks each vehicle should generate over the episode
        # task_size_range: (min_MB, max_MB)
        self.tasks_per_vehicle = self.simulation_params.get("tasks_per_vehicle", None)
        self.task_size_range = (
            self.task_params.get("task_size_min_mb", 10.0),
            self.task_params.get("task_size_max_mb", 40.0)
        )
        
        # Initialize metrics tracking
        self.metrics = {
            "total_delay": 0.0,
            "total_energy": 0.0,
            "num_tasks": 0,
            "local_executions": 0,
            "edge_executions": 0,
            "cloud_executions": 0,
            "edge_cache_hits": 0,
            "edge_cache_misses": 0,
            "server_utilization": [0.0] * num_edge_servers,
            "bandwidth_usage": [0.0] * num_edge_servers,
            "task_sizes": [],
            "processing_delays": [],
            "transmission_delays": [],
            "energy_consumption": [],
            "cache_decisions": []
        }
        
        # Maximum vehicles per edge node (ρ_max)
        self.max_vehicles_per_edge = 5
        
        # Number of services (NK)
        self.num_services = task_params["num_services"]
        
        # State space dimension for each edge node:
        # I_v,k(t): Task request indicator (ρ_max × NK)
        # cV_v,k(t): Vehicle cache status (ρ_max × NK)
        # B_v,e(t): Bandwidth allocation (ρ_max)
        # γ_v,e(t): SINR (ρ_max)
        # cE_e,k(t): Edge cache status (NK)
        edge_state_dim = (
            (self.max_vehicles_per_edge * self.num_services) +  # I_v,k(t)
            (self.max_vehicles_per_edge * self.num_services) +  # cV_v,k(t)
            self.max_vehicles_per_edge +  # B_v,e(t)
            self.max_vehicles_per_edge +  # γ_v,e(t)
            self.num_services  # cE_e,k(t)
        )
        
        # Full state space (all edge nodes)
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(edge_state_dim * num_edge_servers,),
            dtype=np.float32
        )
        
        # Action space for each edge node:
        # cE_e,k(t): Binary cache decision for each service (NK)
        # oV_v,k(t): Continuous offload ratio to edge (ρ_max × NK)
        # oE_e,k(t): Continuous offload ratio to edge pool (NK)
        action_dim = (
            self.num_services +  # cE_e,k(t)
            (self.max_vehicles_per_edge * self.num_services) +  # oV_v,k(t)
            self.num_services  # oE_e,k(t)
        )
        
        # Full action space (all edge nodes)
        self.action_space = spaces.Box(
            low=0,
            high=1,
            shape=(action_dim * num_edge_servers,),
            dtype=np.float32
        )
        
        self.reset()
    
    def _create_vehicles(self) -> List[Vehicle]:
        """Create vehicles with specified parameters."""
        vehicles = []
        for i in range(self.num_vehicles):
            vehicles.append(Vehicle(
                id=i,
                position=(
                    random.uniform(0, self.area_size[0]),
                    random.uniform(0, self.area_size[1])
                ),
                storage_capacity=self.vehicle_params["storage_capacity"],
                cpu_freq=self.vehicle_params["cpu_freq"],
                cached_services=[],
                bandwidth=0.0,  # Will be allocated by edge servers
                sinr=0.0  # Will be calculated based on position
            ))
        return vehicles
    
    def _create_edge_servers(self) -> List[EdgeServer]:
        """Create edge servers with specified parameters."""
        servers = []
        for i in range(self.num_edge_servers):
            servers.append(EdgeServer(
                id=i,
                position=(
                    random.uniform(0, self.area_size[0]),
                    random.uniform(0, self.area_size[1])
                ),
                range=self.edge_params["range"],
                bandwidth=self.edge_params["bandwidth"],
                storage_capacity=self.edge_params["storage"],
                cpu_freq=self.edge_params["cpu_freq"],
                cached_services=[],
                current_load=0.0,
                vehicles=[]  # Will be updated based on vehicle positions
            ))
        return servers
    
    def _update_vehicle_edge_associations(self):
        """Update which vehicles are in range of each edge server."""
        # Clear current associations
        for server in self.edge_servers:
            server.vehicles = []
        
        # Update associations based on distance
        for vehicle in self.vehicles:
            for server in self.edge_servers:
                distance = np.sqrt(
                    (vehicle.position[0] - server.position[0])**2 +
                    (vehicle.position[1] - server.position[1])**2
                )
                if distance <= server.range:
                    server.vehicles.append(vehicle.id)
                    # Calculate and update SINR (simplified model)
                    vehicle.sinr = 1.0 / (distance + 1e-6)  # Avoid division by zero
    
    def _get_edge_state(self, edge_server: EdgeServer) -> np.ndarray:
        """Get state vector for a single edge server."""
        # Initialize state components
        I_vk = np.zeros((self.max_vehicles_per_edge, self.num_services))
        cV_vk = np.zeros((self.max_vehicles_per_edge, self.num_services))
        B_v = np.zeros(self.max_vehicles_per_edge)
        gamma_v = np.zeros(self.max_vehicles_per_edge)
        cE_k = np.zeros(self.num_services)
        
        # Fill in state information
        for idx, vehicle_id in enumerate(edge_server.vehicles[:self.max_vehicles_per_edge]):
            vehicle = self.vehicles[vehicle_id]
            # Task requests (random for now)
            I_vk[idx] = np.random.binomial(1, 0.3, self.num_services)
            # Vehicle cache status
            for service_id in vehicle.cached_services:
                cV_vk[idx, service_id] = 1
            # Bandwidth allocation (equal for now)
            B_v[idx] = edge_server.bandwidth / len(edge_server.vehicles)
            # SINR
            gamma_v[idx] = vehicle.sinr
        
        # Edge server cache status
        for service_id in edge_server.cached_services:
            cE_k[service_id] = 1
        
        # Flatten and concatenate
        return np.concatenate([
            I_vk.flatten(),
            cV_vk.flatten(),
            B_v,
            gamma_v,
            cE_k
        ])
    
    def _get_observation(self) -> np.ndarray:
        """Get full system state observation."""
        if self._is_done():
            return np.zeros(self.observation_space.shape[0], dtype=np.float32)
        
        # Update vehicle-edge associations
        self._update_vehicle_edge_associations()
        
        # Get state for each edge server
        edge_states = []
        for server in self.edge_servers:
            edge_states.append(self._get_edge_state(server))
        
        return np.concatenate(edge_states).astype(np.float32)
    
    def reset(self, seed=None) -> Tuple[np.ndarray, dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.vehicles = self._create_vehicles()
        self.edge_servers = self._create_edge_servers()
        self.current_time = 0.0
        self.time_slot = 0
        
        # Track how many tasks each vehicle has generated (for quota control)
        if self.tasks_per_vehicle is not None:
            self._vehicle_task_counts = [0 for _ in range(self.num_vehicles)]
        else:
            self._vehicle_task_counts = None
        
        observation = self._get_observation()
        return observation, {}
    
    def _is_done(self) -> bool:
        """Check if episode is done (reached max time slots)."""
        # Done when max time slots reached
        time_done = self.time_slot >= self.simulation_params["time_slots"]
        # Or when all vehicles have met their task quotas (if enabled)
        quota_done = False
        if self.tasks_per_vehicle is not None and getattr(self, "_vehicle_task_counts", None) is not None:
            quota_done = all(count >= self.tasks_per_vehicle for count in self._vehicle_task_counts)
        return time_done or quota_done
    
    def _parse_action(self, action: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Parse flat action vector into per-edge server components."""
        action_size = len(action) // self.num_edge_servers
        edge_actions = []
        
        for i in range(self.num_edge_servers):
            start_idx = i * action_size
            edge_action = action[start_idx:start_idx + action_size]
            
            # Split into components
            cE = edge_action[:self.num_services]  # Cache decisions
            oV_start = self.num_services
            oV_size = self.max_vehicles_per_edge * self.num_services
            oV = edge_action[oV_start:oV_start + oV_size]  # Vehicle offload
            oE = edge_action[oV_start + oV_size:]  # Edge pool offload
            
            edge_actions.append((cE, oV.reshape(self.max_vehicles_per_edge, -1), oE))
        
        return edge_actions
    
    def _calculate_energy(self, computation_cycles: float, is_local: bool, is_edge: bool) -> float:
        """Calculate energy consumption for task execution."""
        if is_local:
            # Local execution energy
            return computation_cycles * self.network_params["energy_efficiency"]
        elif is_edge:
            # Edge execution energy (transmission + processing)
            return (self.network_params["edge_power"] * 
                   computation_cycles / self.edge_params["cpu_freq"])
        else:
            # Cloud execution energy (transmission + fixed cloud cost)
            return self.network_params["cloud_power"]

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Take a step in the environment."""
        if self._is_done():
            return self._get_observation(), 0.0, True, False, self.metrics
        
        # Reset episode metrics
        episode_metrics = {
            "total_delay": 0.0,
            "total_energy": 0.0,
            "num_tasks": 0,
            "local_executions": 0,
            "edge_executions": 0,
            "cloud_executions": 0,
            "edge_cache_hits": 0,
            "edge_cache_misses": 0,
            "server_utilization": [0.0] * self.num_edge_servers,
            "bandwidth_usage": [0.0] * self.num_edge_servers,
            "tasks": []  # per-task records for this step
        }
        
        # Parse actions for each edge server
        edge_actions = self._parse_action(action)
        
        # Process actions for each edge server
        for server_idx, (server, (cE, oV, oE)) in enumerate(zip(self.edge_servers, edge_actions)):
            # Update edge server cache
            old_cached = set(server.cached_services)
            new_cached = {i for i, c in enumerate(cE) if c > 0.5}
            server.cached_services = list(new_cached)
            
            # Track cache decisions
            self.metrics["cache_decisions"].append({
                "server_id": server_idx,
                "added": list(new_cached - old_cached),
                "removed": list(old_cached - new_cached)
            })
            
            # Process tasks for vehicles in range
            for v_idx, vehicle_id in enumerate(server.vehicles[:self.max_vehicles_per_edge]):
                vehicle = self.vehicles[vehicle_id]
                
                for k in range(self.num_services):
                    # Determine if we can and should generate a task for this vehicle
                    can_generate = True
                    if self.tasks_per_vehicle is not None:
                        can_generate = self._vehicle_task_counts[vehicle_id] < self.tasks_per_vehicle
                    should_generate = random.random() < 0.3 if self.tasks_per_vehicle is None else can_generate
                    
                    if should_generate and can_generate:
                        episode_metrics["num_tasks"] += 1
                        if self._vehicle_task_counts is not None:
                            self._vehicle_task_counts[vehicle_id] += 1
                        
                        # Calculate offloading ratios
                        local_ratio = 1.0 - oV[v_idx, k]  # Remove max(0, ...) to allow local execution
                        edge_ratio = oV[v_idx, k] * (1.0 - oE[k])
                        cloud_ratio = oV[v_idx, k] * oE[k]
                        
                        # Ensure minimum local execution probability
                        min_local = 0.2  # 20% minimum local execution
                        if local_ratio < min_local:
                            scale = (1.0 - min_local) / (edge_ratio + cloud_ratio)
                            edge_ratio *= scale
                            cloud_ratio *= scale
                            local_ratio = min_local
                        
                        # Normalize ratios
                        total = local_ratio + edge_ratio + cloud_ratio
                        if total > 0:
                            local_ratio /= total
                            edge_ratio /= total
                            cloud_ratio /= total
                        
                        # Calculate task metrics
                        # Sample task input size in MB from configured range
                        input_size = float(np.random.uniform(self.task_size_range[0], self.task_size_range[1]))
                        computation_cycles = (input_size * 8 * 1024 * 1024 * 
                                           self.task_params["computation_intensity"])
                        
                        task_delay = 0.0
                        task_energy = 0.0
                        
                        # Local execution
                        if local_ratio > 0:
                            local_delay = computation_cycles / vehicle.cpu_freq
                            local_energy = self._calculate_energy(computation_cycles, True, False)
                            
                            task_delay += local_ratio * local_delay
                            task_energy += local_ratio * local_energy
                            episode_metrics["local_executions"] += 1
                        
                        # Edge execution
                        if edge_ratio > 0:
                            # Check cache hit
                            is_cached = k in server.cached_services
                            if is_cached:
                                episode_metrics["edge_cache_hits"] += 1
                            else:
                                episode_metrics["edge_cache_misses"] += 1
                            
                            # Calculate delays
                            transmission_delay = input_size / (self.network_params["edge_rate"] / 8)
                            compute_delay = (computation_cycles / server.cpu_freq) * (1 + server.current_load)
                            edge_delay = transmission_delay + compute_delay
                            
                            edge_energy = self._calculate_energy(computation_cycles, False, True)
                            
                            task_delay += edge_ratio * edge_delay
                            task_energy += edge_ratio * edge_energy
                            episode_metrics["edge_executions"] += 1
                            
                            # Update server metrics
                            episode_metrics["server_utilization"][server_idx] += edge_ratio
                            episode_metrics["bandwidth_usage"][server_idx] += (edge_ratio * input_size)
                        
                        # Cloud execution
                        if cloud_ratio > 0:
                            cloud_delay = (input_size / (self.network_params["cloud_rate"] / 8)) + 0.1
                            cloud_energy = self._calculate_energy(computation_cycles, False, False)
                            
                            task_delay += cloud_ratio * cloud_delay
                            task_energy += cloud_ratio * cloud_energy
                            episode_metrics["cloud_executions"] += 1
                        
                        # Update metrics
                        episode_metrics["total_delay"] += task_delay
                        episode_metrics["total_energy"] += task_energy
                        
                        # Store detailed metrics
                        self.metrics["task_sizes"].append(input_size)
                        self.metrics["processing_delays"].append(task_delay)
                        self.metrics["energy_consumption"].append(task_energy)
                        
                        # Store per-task record for the caller
                        episode_metrics["tasks"].append({
                            "vehicle_id": vehicle_id,
                            "service_id": k,
                            "size_mb": input_size,
                            "delay_s": task_delay,
                            "energy_j": task_energy,
                            "ratios": {
                                "local": float(local_ratio),
                                "edge": float(edge_ratio),
                                "cloud": float(cloud_ratio)
                            }
                        })
        
        # Update cumulative metrics (skip non-cumulative structures)
        for key in episode_metrics:
            if key in ["server_utilization", "bandwidth_usage", "tasks"]:
                continue
            if key in self.metrics:
                self.metrics[key] += episode_metrics[key]
        
        # Calculate reward (negative normalized delay)
        avg_delay = episode_metrics["total_delay"] / max(1, episode_metrics["num_tasks"])
        reward = -min(1.0, avg_delay / 2.0)  # Normalize with 2-second threshold
        
        # Update time and get new observation
        self.time_slot += 1
        observation = self._get_observation()
        
        return observation, reward, self._is_done(), False, episode_metrics 