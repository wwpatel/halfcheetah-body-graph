"""Iterate 2: train on 1,000 different cheetahs, test on 100 new ones.

  blind : normal observation only (doesn't know which cheetah it is)
  aware : observation + the cheetah's 15 body numbers (MLP)
  graph : same info as aware, but each body number sits on its own body-part node
  graph_blind : the graph network with NO body numbers (tests: is it the body info, or just the graph network?)

Usage: python train_multi.py --model aware --seed 0
"""
import argparse, csv, os, time
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from cheetah_variants import RandomCheetah, train_set, test_set, distance_to_train
from cheetah_graph import CheetahGraphExtractor

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["blind", "aware", "graph", "graph_blind"], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=2_000_000)
a = p.parse_args()

name = f"multi_{a.model}_s{a.seed}"
os.makedirs("runs", exist_ok=True)
show = a.model in ("aware", "graph")
train, test = train_set(), test_set()

venv = make_vec_env(lambda: RandomCheetah(train, show), n_envs=4, seed=a.seed,
                    monitor_dir=f"runs/{name}_monitor")
kw = {}
if a.model.startswith("graph"):
    kw = dict(features_extractor_class=CheetahGraphExtractor,
              features_extractor_kwargs=dict(use_body=(a.model == "graph")))
model = PPO("MlpPolicy", venv, seed=a.seed, policy_kwargs=kw, verbose=0)

t0 = time.time()
model.learn(total_timesteps=a.steps)
mins = (time.time() - t0) / 60
model.save(f"runs/{name}")

# test: one episode on each of the 100 unseen cheetahs
dist = distance_to_train(test, train)
rows = []
env = RandomCheetah(test, show)
for i in range(len(test)):
    obs, _ = env.reset(seed=i, options={"variant": i})
    total, done = 0.0, False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _ = env.step(act)
        total += r
        done = term or trunc
    rows.append([a.model, a.seed, i, round(float(dist[i]), 3), round(total, 1)])

new = not os.path.exists("test_results.csv")
with open("test_results.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["model", "seed", "test_cheetah", "distance_from_training", "return"])
    w.writerows(rows)
print(f"{name}: avg on 100 new cheetahs = {np.mean([r[-1] for r in rows]):.0f}  ({mins:.0f} min)")
