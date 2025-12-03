import gym
import torch
import torch.nn as nn
import numpy as np
import pickle
from gym.wrappers import RecordVideo
import os

# ==========================================
# 1. 설정 (네 경로 그대로 사용)
# ==========================================
MODEL_PATH = "/home/mhlee/inha_class/LBC/HW2/model_first/best_return_actor_epi18260.pth"
STATS_PATH = "/home/mhlee/inha_class/LBC/HW2/model_first/obs_stats_epi18260.pkl"
VIDEO_DIR  = "./video"  # 새 폴더로 (기존 덮어쓰기 방지)

HIDDEN_DIM    = 256
device        = torch.device("cpu")
EVAL_EPISODES = 5   # 5개 정도 찍으면 충분


# ==========================================
# 2. Obs 정규화 (학습 때 포맷과 동일)
#    {'mean', 'var', 'count'}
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

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.mean  = data['mean']
        self.var   = data['var']
        self.count = data.get('count', 1e-4)
        print(f"✅ Obs stats loaded from: {path}")


# ==========================================
# 3. Actor (학습 때와 동일: log_std 포함)
# ==========================================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),   # [-1, 1]
        )
        self.log_std = nn.Parameter(torch.ones(action_dim) * -1.5)

    def forward(self, state):
        mu = self.net(state)
        return mu


# ==========================================
# 4. 메인: 영상 + 최소속도/평균속도/액션크기 기록
# ==========================================
def main():
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # Walker2d-v3 + 영상 녹화 래퍼
    env = gym.make("Walker2d-v3", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=VIDEO_DIR,
        episode_trigger=lambda ep_id: True,  # 모든 에피소드 저장
        name_prefix="walker_eval"
    )

    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # 정규화 로드
    obs_rms = RunningMeanStd(shape=(state_dim,))
    obs_rms.load(STATS_PATH)

    # 모델 로드
    actor = Actor(state_dim, action_dim).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    actor.load_state_dict(state_dict)
    actor.eval()
    print(f"✅ Model loaded from: {MODEL_PATH}")

    all_min_vels = []
    all_avg_vels = []
    all_avg_acts = []

    print(f"🎬 {EVAL_EPISODES} 회 평가 + 영상 저장 시작...")
    print(f"   저장 위치: {VIDEO_DIR}")

    for epi in range(EVAL_EPISODES):
        obs, info = env.reset()
        done = False
        step_cnt = 0
        total_reward = 0.0

        min_vel = float("inf")
        vel_sum = 0.0
        act_mag_sum = 0.0

        while not done:
            # ==== 관측 정규화 (학습 때와 동일) ====
            obs_norm = obs_rms.normalize(obs)
            obs_norm = np.clip(obs_norm, -10.0, 10.0)
            obs_tensor = torch.from_numpy(obs_norm).float().unsqueeze(0).to(device)

            with torch.no_grad():
                mu = actor(obs_tensor).cpu().numpy()[0]
                action = mu  # 평가에서는 deterministic

            action = np.clip(action, env.action_space.low, env.action_space.high)
            next_obs, reward, terminated, truncated, info = env.step(action)

            # ==== 속도 / 액션 통계 ====
            # Walker2d-v3 info 안에 'x_velocity' 있음
            x_vel = float(info.get("x_velocity", 0.0))
            # 과제 정의 상 그냥 min(v_t)로 써도 되고,
            # 뒤로 가는 구간 무시하려면 max(0, v_t)로 처리:
            x_vel = max(0.0, x_vel)

            if x_vel < min_vel:
                min_vel = x_vel

            vel_sum     += x_vel
            act_mag_sum += np.mean(np.abs(action))

            total_reward += reward
            step_cnt += 1
            obs = next_obs
            done = terminated or truncated

        avg_vel = vel_sum / step_cnt
        avg_act = act_mag_sum / step_cnt

        all_min_vels.append(min_vel)
        all_avg_vels.append(avg_vel)
        all_avg_acts.append(avg_act)

        print(
            f"[Episode {epi+1}] "
            f"Steps={step_cnt}, Return={total_reward:.1f}, "
            f"MinVel={min_vel:.3f}, AvgVel={avg_vel:.3f}, Avg|a|={avg_act:.3f}"
        )

    env.close()

    print("======================================")
    print(f"Eval episodes: {EVAL_EPISODES}")
    print(f"MinVel per episode: {['%.3f' % v for v in all_min_vels]}")
    print(f"➡ 평균 MinVel = {np.mean(all_min_vels):.3f}")
    print(f"➡ 최고 MinVel = {np.max(all_min_vels):.3f}")
    print(f"평균 Forward Velocity = {np.mean(all_avg_vels):.3f}")
    print(f"평균 Action Magnitude = {np.mean(all_avg_acts):.3f}")
    print("======================================")
    print("🎥 영상은", VIDEO_DIR, "폴더에 mp4로 저장됨.")


if __name__ == "__main__":
    main()
