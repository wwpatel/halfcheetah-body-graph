"""Body-graph features extractor for Ant-v5.

The Ant has 9 nodes: the torso, plus a hip and an ankle on each of 4 legs.
Edges follow the real body: torso-hip, hip-ankle.

With contact=True, each node also gets the 6 contact-force numbers of its own
body part, so touch lives on the node where it happens.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# Ant-v5 observation layout (checked against gymnasium 1.x):
#   0      torso height
#   1-4    torso orientation (quaternion)
#   5-12   joint angles  hip_1, ankle_1, hip_2, ankle_2, hip_3, ankle_3, hip_4, ankle_4
#   13-18  torso velocity (3 linear, 3 angular)
#   19-26  joint velocities, same joint order as 5-12
#   27-104 contact forces, 6 numbers per body, bodies 1-13 (13 bodies x 6)
TORSO = list(range(0, 5)) + list(range(13, 19))          # 11 numbers
JOINT_ANGLE = list(range(5, 13))
JOINT_VEL = list(range(19, 27))

# contact-force block for MuJoCo body b starts at 27 + 6*(b-1)
def cfrc(body):
    s = 27 + 6 * (body - 1)
    return list(range(s, s + 6))

# node order: 0 torso, then (hip_k, ankle_k) for legs k = 1..4
# hip_k moves body "aux_k" (bodies 3, 6, 9, 12); ankle_k moves the lower leg (bodies 4, 7, 10, 13)
HIP_BODY = [3, 6, 9, 12]
ANKLE_BODY = [4, 7, 10, 13]
N_NODES = 9


def node_slices(contact):
    nodes = [TORSO + (cfrc(1) if contact else [])]
    for k in range(4):
        hip_j, ank_j = 2 * k, 2 * k + 1
        nodes.append([JOINT_ANGLE[hip_j], JOINT_VEL[hip_j]] + (cfrc(HIP_BODY[k]) if contact else []))
        nodes.append([JOINT_ANGLE[ank_j], JOINT_VEL[ank_j]] + (cfrc(ANKLE_BODY[k]) if contact else []))
    return nodes


def body_edges():
    edges = []
    for k in range(4):
        hip, ank = 1 + 2 * k, 2 + 2 * k
        edges += [(0, hip), (hip, 0), (hip, ank), (ank, hip)]
    edges += [(i, i) for i in range(N_NODES)]  # self loops
    return torch.tensor(edges, dtype=torch.long).t()


class AntGraphExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, contact=False, hidden=64, heads=2):
        super().__init__(observation_space, features_dim=N_NODES * hidden)
        self.slices = node_slices(contact)
        width = max(len(s) for s in self.slices)
        # gather index + mask so every node becomes a fixed-width row
        idx = torch.zeros(N_NODES, width, dtype=torch.long)
        mask = torch.zeros(N_NODES, width)
        for n, s in enumerate(self.slices):
            idx[n, : len(s)] = torch.tensor(s)
            mask[n, : len(s)] = 1
        self.register_buffer("idx", idx)
        self.register_buffer("mask", mask)
        # each node gets its own input layer (a torso is not a hip)
        self.enc_w = nn.Parameter(torch.randn(N_NODES, width, hidden) * (1 / width) ** 0.5)
        self.enc_b = nn.Parameter(torch.zeros(N_NODES, hidden))
        self.gat1 = GATConv(hidden, hidden, heads=heads, concat=False, add_self_loops=False)
        self.gat2 = GATConv(hidden, hidden, heads=heads, concat=False, add_self_loops=False)
        self.register_buffer("edges", body_edges())
        self.hidden = hidden
        self._cache = {}

    def _batch_edges(self, B):
        if B not in self._cache:
            offs = torch.arange(B, device=self.edges.device).repeat_interleave(self.edges.shape[1]) * N_NODES
            self._cache[B] = self.edges.repeat(1, B) + offs
        return self._cache[B]

    def forward(self, obs):
        B = obs.shape[0]
        x = obs[:, self.idx] * self.mask                     # (B, N, width)
        x = torch.relu(torch.einsum("bnw,nwh->bnh", x, self.enc_w) + self.enc_b)
        x = x.reshape(B * N_NODES, self.hidden)
        e = self._batch_edges(B)
        x = torch.relu(self.gat1(x, e)) + x
        x = torch.relu(self.gat2(x, e)) + x
        return x.reshape(B, N_NODES * self.hidden)
