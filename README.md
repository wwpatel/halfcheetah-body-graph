# Body-as-a-graph policies for legged robots

What happens if you give a robot's policy network a graph of its own body, with each number attached to the body part it belongs to, instead of one flat list of numbers?

This repo has the code and results behind my poster at the IEEE-RAS Humanoids 2026 workshop "Multimodal Data for Humanoid Whole-Body Control and Manipulation." It is a student project (Amelia Patel, TKS), run in simulation on a laptop CPU. Treat the results as preliminary.

## The idea

A normal policy network (an MLP) takes the robot's state as one flat list and has to work out which number belongs to which body part. Here, each body part is a node in a graph, each physical connection is an edge, and every node carries only its own numbers (its joint angle and speed, plus its mass and motor strength when body data is on). Two graph attention layers let neighbouring parts share information. The node outputs are joined into one vector that feeds PPO's actor and critic.

The graph network replaces the first layers of the MLP. Everything else about the training is the same.

## What is in the repo

| Folder | What it is |
|---|---|
| repo root | Build 1: replication of the Body Transformer idea on HalfCheetah (`graph_model.py`, `train_baseline.py`, `train_graph.py`, `test.py`) |
| `iterate-1-ant/` | Iterate 1: does adding touch (contact forces) help on Ant? |
| `iterate-2-cheetahs/` | Iterate 2: does body data help across 1,000 different cheetah bodies? |

## Iterate 1: Ant with touch

- Environment: Ant-v5 (Gymnasium, MuJoCo), 1M steps, VecNormalize, 3 seeds, 10 evaluation episodes each.
- Graph nodes: torso plus a hip and an ankle for each of 4 legs.
- Touch: contact forces (6 numbers for each of 13 bodies, 78 in total). The graph only receives 54 of the 78, because the upper-leg links have no node. The MLP receives all 78.

| Setup | Mean return (3 seeds) |
|---|---|
| MLP, no touch | 1731 |
| MLP, touch | 392 (down 77%) |
| Graph, no touch | 1124 |
| Graph, touch | 660 (down 41%) |

Touch hurt both networks. The graph lost less, but without touch the MLP scored higher, so this experiment does not show that the graph is better on Ant.

## Iterate 2: 1,000 cheetah bodies

- Environment: HalfCheetah-v5 with a wrapper that randomizes 15 body parameters on a log scale: torso mass, 6 part masses, 6 motor strengths, damping and friction.
- Training bodies: 1,000 random cheetahs with every parameter between 0.6x and 1.6x of normal.
- Test bodies: 100 unseen cheetahs with parameters between 0.35x and 2.5x, so some are far outside the training range. One deterministic episode per test cheetah.
- Training: 2M steps, 4 parallel environments, no VecNormalize, 3 seeds per model.

Four models, so that each comparison changes one thing:

| Model | Network | Gets body data? |
|---|---|---|
| `blind` | MLP | no |
| `aware` | MLP | yes (15 numbers appended to the input) |
| `graph_blind` | graph | no |
| `graph` | graph | yes (each number on its own node) |

Mean return on the 100 unseen bodies, per seed:

| Model | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| blind | 572 | 588 | 363 | 508 |
| aware | 348 | 457 | 488 | 431 |
| graph_blind | 817 | 326 | 1084 | 742 |
| graph | 1027 | 904 | 1104 | 1012 |

Mean return by how far the test body is from the training set:

| Model | Similar | Medium | Very different |
|---|---|---|---|
| blind | 622 | 488 | 410 |
| aware | 477 | 423 | 391 |
| graph_blind | 893 | 632 | 697 |
| graph | 1131 | 949 | 952 |

What the data supports:
- The graph with body data beat both MLPs. Its worst seed (904) is above every MLP seed.
- The graph without body data scored above the plain MLP on average, but the seed ranges overlap.
- Body data seemed to help the graph. The seed ranges overlap, so this is suggestive only.
- Body data did not help the MLP. The ranges overlap, so I do not claim it hurt.

## Limitations

- Only 3 seeds per setup, and the seeds vary a lot (graph_blind ranged from 326 to 1084). Limited compute (CPU only) is why.
- Simulation only, on simple robots.
- Ant used VecNormalize and the cheetah did not, so scores should not be compared between the two experiments.
- On Ant, the graph did not receive all contact forces (54 of 78).
- A hypothesis I did not test: the MLP gets confused because it has to work out which appended number belongs to which part.
- A few training logs were corrupted by runs that overlapped. This does not affect the final test scores, which come from the saved models.

## Running it

Python with `gymnasium[mujoco]`, `stable-baselines3`, `torch`, and `torch_geometric`.

Iterate 2, one model and one seed:
```
cd iterate-2-cheetahs
python train_multi.py --model graph --seed 0 --steps 2000000
```
`--model` is one of `blind`, `aware`, `graph`, `graph_blind`. `run_multi.sh` runs the full set, and `python summarize_multi.py` prints the table above from `test_results.csv`.

Iterate 1: see `run_all.sh` for the exact runs, and `python summarize.py` for the summary. `results.csv` can contain repeated rows from restarted runs, and the summary script removes them.

## Next

Humanoid-v5, then a Unitree G1 in simulation with touch on the foot and hand nodes, with more seeds.

## References

- Sferrazza et al., "Body Transformer: Leveraging Robot Embodiment for Policy Learning" (2024), the idea this builds on.
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017).
