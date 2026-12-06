"""Body graph for the half-cheetah, now with each part's own body numbers on its node.

Nodes: 0 torso, 1-3 back leg (thigh, shin, foot), 4-6 front leg (thigh, shin, foot).
HalfCheetah-v5 observation (17): 0 root height, 1 root angle, 2-7 joint angles,
8-10 root velocities, 11-16 joint velocities. Body numbers (15) start at index 17.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

N = 7
P = 17  # where the body numbers start


def node_slices(use_body=True):
    if not use_body:  # same graph, but no body numbers (control experiment)
        return [[0, 1, 8, 9, 10]] + [[2 + j, 11 + j] for j in range(6)]
    torso = [0, 1, 8, 9, 10, P + 0, P + 13, P + 14]   # pose, speed, torso mass, damping, friction
    joints = [[2 + j, 11 + j, P + 1 + j, P + 7 + j] for j in range(6)]  # angle, speed, part mass, motor strength
    return [torso] + joints


def edges():
    e = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6)]
    e = e + [(b, a) for a, b in e] + [(i, i) for i in range(N)]
    return torch.tensor(e, dtype=torch.long).t()


class CheetahGraphExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, hidden=64, heads=2, use_body=True):
        super().__init__(observation_space, features_dim=N * hidden)
        sl = node_slices(use_body)
        width = max(len(s) for s in sl)
        idx, mask = torch.zeros(N, width, dtype=torch.long), torch.zeros(N, width)
        for n, s in enumerate(sl):
            idx[n, : len(s)] = torch.tensor(s); mask[n, : len(s)] = 1
        self.register_buffer("idx", idx); self.register_buffer("mask", mask)
        self.enc_w = nn.Parameter(torch.randn(N, width, hidden) * (1 / width) ** 0.5)
        self.enc_b = nn.Parameter(torch.zeros(N, hidden))
        self.gat1 = GATConv(hidden, hidden, heads=heads, concat=False, add_self_loops=False)
        self.gat2 = GATConv(hidden, hidden, heads=heads, concat=False, add_self_loops=False)
        self.register_buffer("e", edges())
        self.hidden, self._cache = hidden, {}

    def _edges(self, B):
        if B not in self._cache:
            off = torch.arange(B, device=self.e.device).repeat_interleave(self.e.shape[1]) * N
            self._cache[B] = self.e.repeat(1, B) + off
        return self._cache[B]

    def forward(self, obs):
        B = obs.shape[0]
        x = obs[:, self.idx] * self.mask
        x = torch.relu(torch.einsum("bnw,nwh->bnh", x, self.enc_w) + self.enc_b).reshape(B * N, self.hidden)
        e = self._edges(B)
        x = torch.relu(self.gat1(x, e)) + x
        x = torch.relu(self.gat2(x, e)) + x
        return x.reshape(B, N * self.hidden)
