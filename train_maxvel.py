import gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import os
import pickle

# ==========================================
# 1. Hyperparameters
# ==========================================
initial_lr      = 3e-4
final_lr        = 0.0
gamma           = 0.99
gae_lambda      = 0.95
eps_clip        = 0.2
K_epochs        = 10
update_timestep = 4096
max_episodes    = 100000
entropy_coef    = 0.01
target_kl       = 0.02
max_grad_norm   = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
            pickle.dump(
                {"mean": self.mean, "var": self.var, "count": self.count},
                f
            )


# ==========================================
# 3. Task1 Wrapper
#    - 기본 보상 + "잘 서 있을 때만" 작은 양의 보너스
#    - min_velocity 기록 (metric용)
# ==========================================
class Task1Wrapper(gym.Wrapper):
    def __init__(self, env, warmup_steps=100):
        super().__init__(env)
        self.warmup_steps = warmup_steps
        self.reset_stats()

    def reset_stats(self):
        self.min_velocity = float("inf")
        self.step_cnt     = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.reset_stats()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_cnt += 1

        # ====== ① 밸런스 보너스 (절대 빼지 않음, +만 줌) ======
        # Walker2d-v3 관측: 대략 obs[0]=height, obs[1]=torso angle
        height = float(obs[0])
        torso_angle = float(obs[1])

        bonus = 0.0

        # (a) 키가 일정 이상이면 보너스 (넘어지지 않고 서있으면 +)
        #     보통 서있을 때 height ~ 1.0 이상
        if height > 1.0:
            bonus += 0.5 * (height - 1.0)  # 최대 0.5~1 근처

        # (b) 상체가 너무 안 기울어져 있으면 보너스
        #     |angle| < 0.4 rad (~23도) 정도면 나쁘지 않은 자세
        if abs(torso_angle) < 0.4:
            bonus += 0.5 * (0.4 - abs(torso_angle))  # 각도 작을수록 더 보너스

        # 보너스 폭 제한 (너무 커지지 않게)
        bonus = float(np.clip(bonus, 0.0, 1.0))

        reward = reward + bonus  # ✅ 기본 보상에 +만 더함

        # ====== ② Task 1 metric: min_velocity 기록 ======
        x_vel = float(info.get("x_velocity", 0.0))
        x_vel = max(0.0, x_vel)

        if self.step_cnt > self.warmup_steps:
            if self.min_velocity == float("inf"):
                self.min_velocity = x_vel
            else:
                self.min_velocity = min(self.min_velocity, x_vel)

        if terminated:
            self.min_velocity = 0.0

        cur_min = 0.0 if self.min_velocity == float("inf") else self.min_velocity
        info["min_velocity"] = cur_min

        return obs, reward, terminated, truncated, info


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
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),   # action 범위 [-1, 1]
        )
        # 적당한 exploration
        self.log_std = nn.Parameter(torch.ones(action_dim) * -1.5)  # std ≈ 0.22
        self.apply(init_weights)

    def forward(self, state):
        mu = self.net(state)
        std = torch.exp(self.log_std).expand_as(mu)
        return mu, std


class Critic(nn.Module):
    def __init__(self, state_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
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
        self.optimizer = optim.Adam(
            [
                {"params": self.actor.parameters(),  "lr": initial_lr},
                {"params": self.critic.parameters(), "lr": initial_lr},
            ]
        )
        self.memory = []

    def store(self, transition):
        self.memory.append(transition)

    def clear_memory(self):
        self.memory = []

    def make_batch(self):
        states      = np.array([t["state"]      for t in self.memory], dtype=np.float32)
        actions     = np.array([t["action"]     for t in self.memory], dtype=np.float32)
        rewards     = np.array([t["reward"]     for t in self.memory], dtype=np.float32)
        next_states = np.array([t["next_state"] for t in self.memory], dtype=np.float32)
        dones       = np.array([t["done"]       for t in self.memory], dtype=np.float32)
        log_probs   = np.array([t["log_prob"]   for t in self.memory], dtype=np.float32)

        states      = torch.tensor(states,      dtype=torch.float32).to(device)
        actions     = torch.tensor(actions,     dtype=torch.float32).to(device)
        rewards     = torch.tensor(rewards,     dtype=torch.float32).unsqueeze(-1).to(device)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(device)
        dones       = torch.tensor(dones,       dtype=torch.float32).unsqueeze(-1).to(device)
        log_probs   = torch.tensor(log_probs,   dtype=torch.float32).unsqueeze(-1).to(device)

        return states, actions, rewards, next_states, dones, log_probs

    def linear_anneal_lr(self, progress):
        lr = initial_lr + progress * (final_lr - initial_lr)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def train(self):
        states, actions, rewards, next_states, dones, old_log_probs = self.make_batch()

        with torch.no_grad():
            values      = self.critic(states)
            next_values = self.critic(next_states)

            # dones: "terminated"만 1, TimeLimit는 0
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

            actor_loss  = -torch.min(surr1, surr2).mean()
            value       = self.critic(states)
            critic_loss = F.mse_loss(value, td_targets)

            entropy = dist.entropy().sum(dim=1, keepdim=True).mean()

            loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy

            with torch.no_grad():
                approx_kl = (old_log_probs - log_probs_new).mean().item()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()),
                max_grad_norm,
            )
            self.optimizer.step()

            if approx_kl > target_kl:
                break

        self.clear_memory()


# ==========================================
# 6. Main Training Loop
# ==========================================
def main():
    save_dir = "./walker_balance_bonus_ppo"
    os.makedirs(save_dir, exist_ok=True)

    env = gym.make("Walker2d-v3")
    env = Task1Wrapper(env)  # 기본 보상 + 밸런스 보너스

    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    obs_rms = RunningMeanStd(shape=(state_dim,))
    agent   = PPO(state_dim, action_dim)

    score_history  = []
    minvel_history = []
    step_history   = []

    best_avg_return  = -1e9
    timestep = 0

    print("🚶 Training Walker2d-v3 with PPO + (only positive) balance bonus")

    for epi in range(max_episodes):
        progress = epi / max_episodes
        agent.linear_anneal_lr(progress)

        obs, info = env.reset()
        obs_rms.update(obs)
        state = obs_rms.normalize(obs)
        state = np.clip(state, -10.0, 10.0)

        done = False
        score = 0.0
        ep_steps = 0
        last_info = info

        while not done:
            ep_steps += 1
            timestep += 1

            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            with torch.no_grad():
                mu, std = agent.actor(state_tensor)
                dist = Normal(mu, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=1)

            action_np = action.squeeze(0).cpu().numpy()
            action_clipped = np.clip(
                action_np,
                env.action_space.low,
                env.action_space.high
            )

            next_obs, reward, terminated, truncated, info = env.step(action_clipped)

            # GAE용 done: 진짜 죽었을 때만 1
            done_gae = float(terminated)
            # 루프 종료 조건: 죽었거나, TimeLimit
            done = terminated or truncated

            obs_rms.update(next_obs)
            next_state = obs_rms.normalize(next_obs)
            next_state = np.clip(next_state, -10.0, 10.0)

            # 보상 스케일링은 일단 그대로 사용 (필요하면 /10.0 해도 됨)
            reward_scaled = reward

            agent.store(
                {
                    "state":      state,
                    "action":     action_np,
                    "reward":     reward_scaled,
                    "next_state": next_state,
                    "done":       done_gae,
                    "log_prob":   log_prob.item(),
                }
            )

            state = next_state
            score += reward
            last_info = info

            if timestep % update_timestep == 0:
                agent.train()

            if done:
                break

        min_vel = float(last_info.get("min_velocity", 0.0))
        score_history.append(score)
        minvel_history.append(min_vel)
        step_history.append(ep_steps)

        if epi % 20 == 0 and epi > 0:
            avg_score = np.mean(score_history[-20:])
            avg_min   = np.mean(minvel_history[-20:])
            avg_step  = np.mean(step_history[-20:])
            curr_lr   = agent.optimizer.param_groups[0]["lr"]

            print(
                f"Epi {epi:4d} | "
                f"Return {avg_score:8.1f} | "
                f"MinVel {avg_min:5.3f} | "
                f"Steps {avg_step:5.0f} | "
                f"LR {curr_lr:.2e}"
            )

            if avg_score > best_avg_return:
                best_avg_return = avg_score
                torch.save(
                    agent.actor.state_dict(),
                    os.path.join(save_dir, f"best_return_actor_epi{epi}.pth"),
                )
                obs_rms.save(os.path.join(save_dir, f"obs_stats_epi{epi}.pkl"))
                print(f"   ➜ ★ New best return: {avg_score:.1f}, model saved.")

    env.close()


if __name__ == "__main__":
    main()
