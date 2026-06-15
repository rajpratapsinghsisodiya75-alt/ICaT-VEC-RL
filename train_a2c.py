import os
import random
import numpy as np
import pandas as pd
from tqdm import tqdm

from train_model import create_environment
from a2c_model.a2c import A2C


# ==========================
# Configuration
# ==========================
NUM_VEHICLES = 10
TASK_RANGES = [50, 100, 150, 200]

TASK_SIZE_MIN = 10.0
TASK_SIZE_MAX = 40.0

NUM_EPISODES = 1000
MAX_STEPS = 100

RESULTS_DIR = "results"
SEED = 42


# ==========================
# Set Random Seeds
# ==========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


# ==========================
# Train Function
# ==========================
def train_a2c(tpv):

    print(f"\n🚀 Training A2C for {tpv} Tasks/Vehicle")
    print("=" * 50)

    env = create_environment(
        num_vehicles=NUM_VEHICLES,
        tasks_per_vehicle=tpv,
        task_size_min_mb=TASK_SIZE_MIN,
        task_size_max_mb=TASK_SIZE_MAX
    )

    agent = A2C(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        lr_actor=1e-4,
        lr_critic=1e-3
    )

    reward_history = []
    best_avg_reward = float("-inf")

    for episode in tqdm(
            range(NUM_EPISODES),
            desc=f"A2C Training (TPV={tpv})"):

        state, _ = env.reset()
        episode_reward = 0

        for step in range(MAX_STEPS):

            action = agent.select_action(state)

            next_state, reward, done, _, _ = env.step(action)

            agent.train_step(
                state,
                action,
                reward,
                next_state,
                done
            )

            episode_reward += reward
            state = next_state

            if done:
                break

        reward_history.append(episode_reward)

        # Moving average of last 50 episodes
        if len(reward_history) >= 50:
            avg_reward = np.mean(reward_history[-50:])

            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward

                model_path = os.path.join(
                    RESULTS_DIR,
                    f"a2c_best_tpv{tpv}.pth"
                )

                agent.save(model_path)

        # Print progress every 100 episodes
        if (episode + 1) % 100 == 0:
            avg = np.mean(reward_history[-100:])
            print(
                f"\nEpisode {episode+1}"
                f" | Avg Reward: {avg:.2f}"
            )

    # Save reward history
    df = pd.DataFrame({
        "Episode": range(1, NUM_EPISODES + 1),
        "Reward": reward_history
    })

    csv_path = os.path.join(
        RESULTS_DIR,
        f"a2c_rewards_tpv{tpv}.csv"
    )

    df.to_csv(csv_path, index=False)

    print(f"✅ Model saved for TPV={tpv}")
    print(f"📊 Reward history saved.")

    env.close()


# ==========================
# Main
# ==========================
def main():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    set_seed(SEED)

    for tpv in TASK_RANGES:
        try:
            train_a2c(tpv)
        except Exception as e:
            print(f"❌ Error while training TPV={tpv}")
            print(e)

    print("\n🎉 All A2C models trained successfully!")


if __name__ == "__main__":
    main()
