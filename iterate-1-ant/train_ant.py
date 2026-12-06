"""Iterate 1: does knowing its body help a robot use touch?

2 x 2 experiment on Ant-v5:
  model   = mlp | graph
  contact = 0 (no touch in the observation) | 1 (touch included)

Usage:
  python train_ant.py --model graph --contact 1 --seed 0
"""
import argparse, csv, os, time
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from ant_graph import AntGraphExtractor

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["mlp", "graph"], required=True)
p.add_argument("--contact", type=int, choices=[0, 1], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=1_000_000)
a = p.parse_args()

name = f"ant_{a.model}_c{a.contact}_s{a.seed}"
os.makedirs("runs", exist_ok=True)

def make():
    env = gym.make("Ant-v5", include_cfrc_ext_in_observation=bool(a.contact))
    return Monitor(env, f"runs/{name}")

venv = VecNormalize(DummyVecEnv([make]), norm_obs=True, norm_reward=True)
venv.seed(a.seed)

policy_kwargs = {}
if a.model == "graph":
    policy_kwargs = dict(features_extractor_class=AntGraphExtractor,
                         features_extractor_kwargs=dict(contact=bool(a.contact)))

model = PPO("MlpPolicy", venv, seed=a.seed, policy_kwargs=policy_kwargs, verbose=0)
t0 = time.time()
model.learn(total_timesteps=a.steps)
mins = (time.time() - t0) / 60
model.save(f"runs/{name}")
venv.save(f"runs/{name}_vecnorm.pkl")

# evaluate 10 episodes with frozen normalization
venv.training = False
venv.norm_reward = False
returns = []
for ep in range(10):
    obs = venv.reset()
    done, total = False, 0.0
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, d, info = venv.step(act)
        total += venv.get_original_reward()[0]
        done = d[0]
    returns.append(total)

mean, std = float(np.mean(returns)), float(np.std(returns))
print(f"{name}: {mean:.0f} +/- {std:.0f}  ({mins:.0f} min)")
new = not os.path.exists("results.csv")
with open("results.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["model", "contact", "seed", "steps", "mean_return", "std_return", "minutes"])
    w.writerow([a.model, a.contact, a.seed, a.steps, round(mean, 1), round(std, 1), round(mins, 1)])
