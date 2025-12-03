import gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import imageio

# ==========================================
# 1. Hyperparameters
# ==========================================
env_id          = "Walker2d-v3"
seed            = 42
initial_lr      = 3e-4
final_lr        = 0.0
gamma           = 0.99
gae_lambda      = 0.95
eps_clip        = 0.2
K_epochs        = 10
update_timestep = 4096
max_episodes    = 20000   
entropy_coef    = 0.01
target_kl       = 0.02
max_grad_norm   = 0.5

# ---- Task 2 Reward Weights ----
target_velocity = 1.0     
w_velocity      = 2.0     
w_energy        = 0.05    
w_alive         = 1.0     

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
save_dir = "./hw2_task2_energy"
os.makedirs(save_dir, exist_ok=True)

# ==========================================
# 2. Observation Normalization
# ==========================================
class RunningMeanStd:
    def __init__(self, shape):
        self.mean  = np.zeros(shape, dtype=np.float64)
        self.var   = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.array(x, dtype=np.float64)
        batch_mean  = x
        batch_var   = np.zeros_like(x)
        batch_count = 1.0
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta     = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2  = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m2 / tot_count
        self.mean  = new_mean
        self.var   = new_var
        self.count = tot_count

    @property
    def std(self):
        return np.sqrt(self.var + 1e-8)

    def normalize(self, x):
        x = np.array(x, dtype=np.float64)
        return (x - self.mean) / self.std

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"mean": self.mean, "var": self.var, "count": self.count}, f)

# ==========================================
# 3. Task 2 Wrapper (Energy Efficiency)
# ==========================================
class Task2EnergyWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.reset_metrics()

    def reset_metrics(self):
        self.ep_vel_sum = 0.0
        self.ep_energy_sum = 0.0
        self.ep_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.reset_metrics()
        return obs, info

    def step(self, action):
        obs, original_reward, terminated, truncated, info = self.env.step(action)
        self.ep_steps += 1

        try:
            x_vel = info['x_velocity']
        except KeyError:
            x_vel = self.env.unwrapped.sim.data.qvel[0]

        # Reward Calculation
        r_alive = w_alive
        r_vel = w_velocity * np.exp(-1.0 * (x_vel - target_velocity)**2)
        energy = np.sum(np.abs(action))
        r_energy = w_energy * energy

        shaped_reward = r_alive + r_vel - r_energy

        if terminated:
            shaped_reward = -1.0

        self.ep_vel_sum += x_vel
        self.ep_energy_sum += energy
        
        return obs, shaped_reward, terminated, truncated, info

    def get_episode_metrics(self):
        if self.ep_steps == 0: return 0.0, 0.0
        avg_vel = self.ep_vel_sum / self.ep_steps
        avg_energy = self.ep_energy_sum / self.ep_steps
        return avg_vel, avg_energy

# ==========================================
# 4. Networks
# ==========================================
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
        nn.init.constant_(m.bias, 0.0)

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, action_dim), nn.Tanh()
        )
        self.log_std = nn.Parameter(torch.ones(action_dim) * -0.5) 
        self.apply(init_weights)

    def forward(self, state):
        mu = self.net(state)
        std = torch.exp(self.log_std).expand_as(mu)
        return mu, std

class Critic(nn.Module):
    def __init__(self, state_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1)
        )
        self.apply(init_weights)

    def forward(self, state):
        return self.net(state)

# ==========================================
# 5. PPO Agent
# ==========================================
class PPO:
    def __init__(self, state_dim, action_dim):
        self.actor  = Actor(state_dim, action_dim).to(device)
        self.critic = Critic(state_dim).to(device)
        self.optimizer = optim.Adam([
            {"params": self.actor.parameters(),  "lr": initial_lr},
            {"params": self.critic.parameters(), "lr": initial_lr},
        ])
        self.memory = []

    def store(self, transition):
        self.memory.append(transition)

    def clear_memory(self):
        self.memory = []

    def make_batch(self):
        states      = np.array([t["state"] for t in self.memory], dtype=np.float32)
        actions     = np.array([t["action"] for t in self.memory], dtype=np.float32)
        rewards     = np.array([t["reward"] for t in self.memory], dtype=np.float32)
        next_states = np.array([t["next_state"] for t in self.memory], dtype=np.float32)
        dones       = np.array([t["done"] for t in self.memory], dtype=np.float32)
        log_probs   = np.array([t["log_prob"] for t in self.memory], dtype=np.float32)

        return (torch.tensor(x).to(device) for x in [states, actions, rewards, next_states, dones, log_probs])

    def linear_anneal_lr(self, progress):
        lr = initial_lr + progress * (final_lr - initial_lr)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def train(self):
        states, actions, rewards, next_states, dones, old_log_probs = self.make_batch()
        rewards = rewards.unsqueeze(-1); dones = dones.unsqueeze(-1); old_log_probs = old_log_probs.unsqueeze(-1)

        with torch.no_grad():
            values = self.critic(states)
            next_values = self.critic(next_states)
            deltas = rewards + gamma * next_values * (1.0 - dones) - values
            advantages = torch.zeros_like(rewards)
            gae = 0.0
            for t in reversed(range(len(rewards))):
                gae = deltas[t] + gamma * gae_lambda * (1.0 - dones[t]) * gae
                advantages[t] = gae
            td_targets = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(K_epochs):
            mu, std = self.actor(states)
            dist = Normal(mu, std)
            log_probs_new = dist.log_prob(actions).sum(dim=1, keepdim=True)
            ratio = torch.exp(log_probs_new - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * advantages
            loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(self.critic(states), td_targets) - entropy_coef * dist.entropy().mean()
            
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(self.actor.parameters())+list(self.critic.parameters()), max_grad_norm)
            self.optimizer.step()
            
            if (old_log_probs - log_probs_new).mean().item() > target_kl: break
        self.clear_memory()

# ==========================================
# 6. Plotting & Video Utils
# ==========================================
def plot_learning_curve(score_hist, vel_hist, energy_hist, step_hist, save_path):
    # [수정] 그래프를 4개로 늘림 (Steps 포함)
    fig, ax = plt.subplots(4, 1, figsize=(10, 20))
    
    # 1. Return
    ax[0].plot(score_hist, label="Episodic Return")
    ax[0].set_title("Learning Curve: Return")
    ax[0].set_ylabel("Return")
    ax[0].grid(True)
    
    # 2. Velocity
    ax[1].plot(vel_hist, color='orange', label="Avg Velocity")
    ax[1].axhline(y=1.0, color='r', linestyle='--', label="Target (1.0 m/s)")
    ax[1].set_title("Metric: Average Forward Velocity")
    ax[1].set_ylabel("Velocity (m/s)")
    ax[1].legend()
    ax[1].grid(True)
    
    # 3. Energy
    ax[2].plot(energy_hist, color='green', label="Avg Energy (Action L1)")
    ax[2].set_title("Metric: Average Energy Consumption")
    ax[2].set_ylabel("Sum |Action|")
    ax[2].grid(True)

    # 4. Steps (New!)
    ax[3].plot(step_hist, color='purple', label="Episode Length")
    ax[3].set_title("Metric: Episode Length (Steps)")
    ax[3].set_xlabel("Episode")
    ax[3].set_ylabel("Steps")
    ax[3].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"📊 Plots saved to {save_path}")

def save_best_model_video(agent, obs_rms, save_path):
    try:
        env = gym.make(env_id, render_mode="rgb_array")
    except:
        env = gym.make(env_id)
    
    obs, _ = env.reset()
    frames = []
    
    for _ in range(1000):
        try:
            frame = env.render()
            if frame is None: frame = env.render(mode='rgb_array')
        except:
            frame = env.render(mode='rgb_array')
        frames.append(frame)
        
        state = obs_rms.normalize(obs)
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
        with torch.no_grad():
            mu, _ = agent.actor(state_tensor)
            action = mu.squeeze(0).cpu().numpy()
            
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated: break
        
    env.close()
    imageio.mimsave(save_path, frames, fps=30)
    print(f"🎥 Video saved to {save_path}")

# ==========================================
# 7. Main Training Loop
# ==========================================
def main():
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    env = gym.make(env_id)
    env = Task2EnergyWrapper(env)

    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    obs_rms = RunningMeanStd(shape=(state_dim,))
    agent   = PPO(state_dim, action_dim)

    # Logging Lists
    score_history  = []
    avg_vel_history = []
    avg_energy_history = []
    step_history = []  # [수정] 스텝 기록 추가

    best_avg_return  = -1e9
    timestep = 0

    print(f"🚀 Start Task 2: Energy Efficient Walking (Target 1.0 m/s)")
    print(f"   Max Episodes: {max_episodes}")

    for epi in range(max_episodes):
        progress = epi / max_episodes
        agent.linear_anneal_lr(progress)

        obs, info = env.reset()
        obs_rms.update(obs)
        state = obs_rms.normalize(obs)
        state = np.clip(state, -10.0, 10.0)

        done = False
        score = 0.0
        ep_steps = 0 # [수정] 에피소드 스텝 카운트
        
        while not done:
            timestep += 1
            ep_steps += 1

            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            with torch.no_grad():
                mu, std = agent.actor(state_tensor)
                dist = Normal(mu, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=1)

            action_np = action.squeeze(0).cpu().numpy()
            action_clipped = np.clip(action_np, -1.0, 1.0)

            next_obs, reward, terminated, truncated, info = env.step(action_clipped)
            
            done_gae = float(terminated)
            done = terminated or truncated

            obs_rms.update(next_obs)
            next_state = obs_rms.normalize(next_obs)
            next_state = np.clip(next_state, -10.0, 10.0)

            agent.store({
                "state": state, "action": action_np, "reward": reward,
                "next_state": next_state, "done": done_gae, "log_prob": log_prob.item()
            })

            state = next_state
            score += reward

            if timestep % update_timestep == 0:
                agent.train()

        # Episode Metric Reporting
        avg_vel, avg_energy = env.get_episode_metrics()
        
        score_history.append(score)
        avg_vel_history.append(avg_vel)
        avg_energy_history.append(avg_energy)
        step_history.append(ep_steps) # [수정] 기록

        # Logging & Saving
        if epi % 50 == 0:
            avg_score_100  = np.mean(score_history[-50:])
            avg_vel_100    = np.mean(avg_vel_history[-50:])
            avg_energy_100 = np.mean(avg_energy_history[-50:])
            avg_step_100   = np.mean(step_history[-50:]) # [수정] 평균 스텝 계산
            curr_lr        = agent.optimizer.param_groups[0]["lr"]

            # [수정] 출력에 Steps 포함
            print(f"Epi {epi:5d} | Return {avg_score_100:6.1f} | "
                  f"Vel {avg_vel_100:5.2f} | "
                  f"Energy {avg_energy_100:5.2f} | "
                  f"Steps {avg_step_100:4.0f} | "
                  f"LR {curr_lr:.2e}")

            if avg_score_100 > best_avg_return and epi > 500:
                best_avg_return = avg_score_100
                torch.save(agent.actor.state_dict(), os.path.join(save_dir, "best_task2_actor.pth"))
                obs_rms.save(os.path.join(save_dir, "best_task2_obs.pkl"))
                print(f"   ➜ ★ New Best Model Saved!")

    # ==========================================
    # 8. Final Report Generation
    # ==========================================
    print("🏁 Training Finished. Generating Report Materials...")
    
    plot_path = os.path.join(save_dir, "learning_curves_task2.png")
    # [수정] plot 함수에 step_history 전달
    plot_learning_curve(score_history, avg_vel_history, avg_energy_history, step_history, plot_path)
    
    best_actor_path = os.path.join(save_dir, "best_task2_actor.pth")
    if os.path.exists(best_actor_path):
        agent.actor.load_state_dict(torch.load(best_actor_path))
        print("✅ Loaded Best Model for Video Generation")
        
    video_path = os.path.join(save_dir, "task2_final_policy.mp4")
    save_best_model_video(agent, obs_rms, video_path)

    env.close()

if __name__ == "__main__":
    main()