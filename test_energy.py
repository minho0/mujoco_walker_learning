import gym
import torch
import torch.nn as nn
import numpy as np
import imageio
import os
import pickle

# ==========================================
# 1. 클래스 정의 (학습 환경과 동일)
# ==========================================
class RunningMeanStd:
    def __init__(self, shape):
        self.mean  = np.zeros(shape, dtype=np.float64)
        self.var   = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    @property
    def std(self):
        return np.sqrt(self.var + 1e-8)

    def normalize(self, x):
        x = np.array(x, dtype=np.float64)
        return (x - self.mean) / self.std

class Task2EnergyWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, info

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

# ==========================================
# 2. 메인 평가 로직
# ==========================================
def main():
    # 설정
    env_id = "Walker2d-v3"
    load_dir = "./hw2_task2_energy"
    model_path = os.path.join(load_dir, "best_task2_actor.pth")
    stats_path = os.path.join(load_dir, "best_task2_obs.pkl")
    
    # 5번 평가 수행
    EVAL_EPISODES = 5
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"📂 Loading from: {load_dir}")

    # 환경 및 모델 초기화
    try:
        env = gym.make(env_id, render_mode="rgb_array")
    except:
        env = gym.make(env_id)
    
    env = Task2EnergyWrapper(env)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = Actor(state_dim, action_dim).to(device)
    obs_rms = RunningMeanStd(shape=(state_dim,))

    # 모델 로드
    if not os.path.exists(model_path):
        print(f"❌ Model missing: {model_path}")
        return
    agent.load_state_dict(torch.load(model_path, map_location=device))
    
    # 정규화 통계 로드
    if not os.path.exists(stats_path):
        print(f"❌ Stats missing: {stats_path}")
        return
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
        obs_rms.mean = stats["mean"]
        obs_rms.var = stats["var"]
    
    print(f"✅ Model & Stats loaded. Starting {EVAL_EPISODES} evaluation episodes...\n")
    print(f"{'Epi':<4} | {'Result':<10} | {'Steps':<6} | {'Avg Vel':<10} | {'Avg Energy':<10} | {'Reward':<8}")
    print("-" * 65)

    # 지표 저장용 리스트
    all_vels = []
    all_energies = []

    for epi in range(EVAL_EPISODES):
        frames = []
        obs, _ = env.reset()
        
        # 에피소드별 통계 초기화
        ep_vel_sum = 0.0
        ep_energy_sum = 0.0
        ep_reward = 0.0
        steps = 0
        done = False

        while not done:
            # 영상 프레임 저장 (모든 에피소드 저장하거나, 필요시 첫 번째만 저장하도록 수정 가능)
            try:
                frame = env.render()
            except:
                frame = env.render(mode='rgb_array')
            if frame is None: frame = env.env.render(mode='rgb_array')
            frames.append(frame)

            # 1. State 정규화 & Clipping
            state = obs_rms.normalize(obs)
            state = np.clip(state, -10.0, 10.0)
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)

            # 2. Action 결정 (Deterministic: Mean 사용)
            with torch.no_grad():
                mu, _ = agent(state_tensor)
                action = mu.squeeze(0).cpu().numpy()

            # 3. Action Clipping & Step
            action = np.clip(action, -1.0, 1.0)
            obs, reward, terminated, truncated, info = env.step(action)
            
            # 4. 지표 계산
            # 속도 (Walker2d-v3는 info['x_velocity'] 제공)
            x_vel = info.get('x_velocity', 0.0)
            ep_vel_sum += x_vel
            
            # 에너지 (Action의 L1 Norm = 토크의 총합)
            energy = np.sum(np.abs(action))
            ep_energy_sum += energy
            
            ep_reward += reward
            steps += 1
            
            # 1000 스텝 제한
            if steps >= 1000:
                truncated = True

            done = terminated or truncated

        # 에피소드 종료 후 평균 계산
        avg_vel = ep_vel_sum / steps if steps > 0 else 0.0
        avg_energy = ep_energy_sum / steps if steps > 0 else 0.0
        
        all_vels.append(avg_vel)
        all_energies.append(avg_energy)

        # 결과 출력
        status = "Success" if steps >= 1000 else "Fell"
        print(f"{epi+1:<4} | {status:<10} | {steps:<6} | {avg_vel:<10.3f} | {avg_energy:<10.3f} | {ep_reward:<8.1f}")

        # 영상 저장 (파일명에 에피소드 번호 포함)
        video_name = f"eval_task2_epi_{epi+1}.mp4"
        imageio.mimsave(os.path.join(load_dir, video_name), frames, fps=30)

    # 전체 평균 출력
    print("-" * 65)
    print(f"📊 Final Average over {EVAL_EPISODES} episodes:")
    print(f"   - Average Velocity : {np.mean(all_vels):.3f} m/s (Target: 1.0)")
    print(f"   - Average Energy   : {np.mean(all_energies):.3f} (Lower is better)")
    print(f"🎥 Videos saved to {load_dir}")

    env.close()

if __name__ == "__main__":
    main()