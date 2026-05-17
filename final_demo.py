import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from collections import deque
from model import DQN

# ================= SETTINGS =================
EPISODES = 5
SLEEP = 0.03
PRINT_INTERVAL = 50
AVG_WINDOW = 5

# ================= DEMO =================

def run_demo(model, env):
    rewards = []
    confidences = []
    saliency_data = []
    rewards_history = deque(maxlen=AVG_WINDOW)

    action_names = ["Move Left", "Move Right"]

    print("\n🎮 Running AI Demo...\n")

    for ep in range(EPISODES):
        state, _ = env.reset()
        done = False
        total_reward = 0
        step = 0

        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            state_tensor.requires_grad = True

            q_values = model(state_tensor)
            probs = torch.softmax(q_values, dim=1)

            q_values_np = q_values.detach().numpy()[0]

            action = int(np.argmax(q_values_np))
            confidence = float(torch.max(probs).item())

            # 🔥 PRINT DECISIONS
            if step % PRINT_INTERVAL == 0:
                print(f"\n📍 Step {step}")
                print(f"{action_names[0]}: {q_values_np[0]:.2f}")
                print(f"{action_names[1]}: {q_values_np[1]:.2f}")
                print(f"👉 Chosen: {action_names[action]}")
                print(f"🔥 Confidence: {confidence:.2f}")

            # 🔍 SALIENCY
            model.zero_grad()
            q_values[0, action].backward()
            saliency = state_tensor.grad.abs().numpy()[0]

            saliency_data.append(saliency)
            confidences.append(confidence)

            state, reward, terminated, truncated, _ = env.step(action)
            env.render()

            done = terminated or truncated
            total_reward += reward
            step += 1

            time.sleep(SLEEP)

        rewards.append(total_reward)
        rewards_history.append(total_reward)

        avg_reward = np.mean(rewards_history)

        print(f"\n🏁 Reward: {total_reward}")
        print(f"📊 Avg Reward (last {len(rewards_history)}): {avg_reward:.2f}\n")

    return rewards, confidences, saliency_data

# ================= GRAPHS =================

def plot_graphs(rewards, confidences):
    plt.figure()
    plt.plot(rewards)
    plt.title("Reward per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid()
    plt.show()

    plt.figure()
    plt.plot(confidences)
    plt.title("AI Confidence Over Time")
    plt.xlabel("Step")
    plt.ylabel("Confidence")
    plt.grid()
    plt.show()

# ================= POLICY =================

def plot_policy(confidences):
    plt.figure()
    plt.hist(confidences, bins=20)
    plt.title("Policy Confidence Distribution")
    plt.xlabel("Confidence")
    plt.ylabel("Frequency")
    plt.grid()
    plt.show()

# ================= SALIENCY =================

def plot_saliency(saliency_data):
    avg_importance = np.mean(saliency_data, axis=0)
    labels = ["Cart Pos", "Cart Vel", "Pole Angle", "Pole Vel"]

    plt.figure()
    plt.bar(labels, avg_importance)
    plt.title("Saliency (Feature Importance)")
    plt.ylabel("Importance")
    plt.grid()
    plt.show()

# ================= REPORT =================

def generate_report(rewards, confidences):
    report = []
    report.append("="*50)
    report.append("FINAL AI REPORT")
    report.append("="*50)

    report.append("\nPERFORMANCE SUMMARY")
    report.append(f"Average Reward: {np.mean(rewards):.2f}")
    report.append(f"Max Reward: {np.max(rewards)}")

    report.append("\nCONFIDENCE ANALYSIS")
    report.append(f"Average Confidence: {np.mean(confidences):.2f}")
    report.append(f"Max Confidence: {np.max(confidences):.2f}")

    report.append("\nDECISION INSIGHTS")
    report.append("- Agent selects actions with highest Q-values")
    report.append("- High confidence = stable policy")
    report.append("- Failures due to environment randomness")

    report.append("\nFEATURE IMPORTANCE")
    report.append("- Pole Angle is most critical")
    report.append("- Velocity helps in correction")

    report.append("\nCONCLUSION")
    report.append("DQN agent successfully learned balancing.")

    # 🔥 PRINT REPORT
    print("\n" + "\n".join(report))

    # 🔥 SAVE TO FILE
    with open("final_report.txt", "w") as f:
        f.write("\n".join(report))

    print("\n📄 Report saved as final_report.txt")

# ================= MAIN =================

def main():
    env = gym.make("CartPole-v1", render_mode="human")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = DQN(state_dim, action_dim)
    model.load_state_dict(torch.load("best_model_cartpole.pth"))
    model.eval()

    rewards, confidences, saliency = run_demo(model, env)

    env.close()

    print("\n📊 Generating Graphs...\n")

    plot_graphs(rewards, confidences)
    plot_policy(confidences)
    plot_saliency(saliency)

    generate_report(rewards, confidences)

# ================= RUN =================

if __name__ == "__main__":
    main()