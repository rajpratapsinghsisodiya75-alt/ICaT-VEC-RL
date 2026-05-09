import os
from tqdm import tqdm
from train_model import create_environment
from a2c_model.a2c import A2C


def main():
    # Train A2C models for all task ranges
    task_ranges = [50, 100, 150, 200]
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    for tpv in task_ranges:
        print(f"\n🚀 Training A2C model for {tpv} tasks per vehicle")
        print("="*50)
        
        env = create_environment(
            num_vehicles=10, 
            tasks_per_vehicle=tpv, 
            task_size_min_mb=10.0, 
            task_size_max_mb=40.0
        )
        
        agent = A2C(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.shape[0],
            lr_actor=1e-4,
            lr_critic=1e-3,
        )

        num_episodes = 1000
        max_steps = 100
        best_reward = float("-inf")

        for _ in tqdm(range(num_episodes), desc=f"Training A2C (TPV: {tpv})"):
            state, _ = env.reset()
            episode_reward = 0.0
            for _ in range(max_steps):
                action = agent.select_action(state)
                next_state, reward, done, _, _ = env.step(action)
                agent.train_step(state, action, reward, next_state, done)
                episode_reward += reward
                state = next_state
                if done:
                    break
            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.save(os.path.join(results_dir, f"a2c_best_tpv{tpv}.pth"))
        
        print(f"✅ A2C training completed for {tpv} tasks per vehicle")
    
    print("\n🎉 All A2C models trained successfully!")


if __name__ == "__main__":
    main()


