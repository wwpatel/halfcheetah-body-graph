"""1,000 different half-cheetahs.

Each cheetah gets 15 body numbers ("embodiment parameters"), all stored as
log-scale multipliers of the normal cheetah (0 = normal, +0.69 = 2x, -0.69 = half):
  0       torso mass
  1-6     mass of each leg part    (bthigh, bshin, bfoot, fthigh, fshin, ffoot)
  7-12    motor strength per joint (same order)
  13      joint stiffness/damping (all joints)
  14      ground friction
"""
import numpy as np
import gymnasium as gym

N_PARAMS = 15
TRAIN_RANGE = (0.6, 1.6)   # training cheetahs: each number between 0.6x and 1.6x normal
TEST_RANGE = (0.35, 2.5)   # test cheetahs: wider, so some are unlike anything seen in training


def sample(n, rng, lo_hi):
    lo, hi = np.log(lo_hi[0]), np.log(lo_hi[1])
    return rng.uniform(lo, hi, size=(n, N_PARAMS)).astype(np.float32)


def train_set(n=1000, seed=0):
    return sample(n, np.random.default_rng(seed), TRAIN_RANGE)


def test_set(n=100, seed=12345):
    return sample(n, np.random.default_rng(seed), TEST_RANGE)


def distance_to_train(test, train):
    """How unlike training is each test cheetah? Distance to its nearest training cheetah."""
    d = np.linalg.norm(test[:, None, :] - train[None, :, :], axis=-1)
    return d.min(axis=1)


class RandomCheetah(gym.Wrapper):
    """Every reset, becomes a random cheetah from `variants`.
    If show_body=True, the 15 body numbers are added to the end of the observation."""

    def __init__(self, variants, show_body, seed=0):
        super().__init__(gym.make("HalfCheetah-v5"))
        self.variants = variants
        self.show_body = show_body
        self.rng = np.random.default_rng(seed)
        m = self.env.unwrapped.model
        self.base = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(),
                         gear=m.actuator_gear.copy(), damping=m.dof_damping.copy(),
                         friction=m.geom_friction.copy())
        self.current = np.zeros(N_PARAMS, dtype=np.float32)
        if show_body:
            low = np.concatenate([self.env.observation_space.low, -np.ones(N_PARAMS) * 2])
            high = np.concatenate([self.env.observation_space.high, np.ones(N_PARAMS) * 2])
            self.observation_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))

    def apply(self, p):
        m, b, s = self.env.unwrapped.model, self.base, np.exp(p)
        m.body_mass[:] = b["mass"]; m.body_inertia[:] = b["inertia"]
        m.body_mass[1] *= s[0]; m.body_inertia[1] *= s[0]          # torso
        for k in range(6):                                          # leg parts are bodies 2-7
            m.body_mass[2 + k] *= s[1 + k]; m.body_inertia[2 + k] *= s[1 + k]
        m.actuator_gear[:] = b["gear"]; m.actuator_gear[:, 0] *= s[7:13]
        m.dof_damping[:] = b["damping"] * s[13]
        m.geom_friction[:] = b["friction"]; m.geom_friction[:, 0] *= s[14]
        self.current = p

    def obs(self, o):
        return np.concatenate([o, self.current]).astype(np.float32) if self.show_body else o

    def reset(self, seed=None, options=None):
        # options={"variant": i} picks a specific cheetah (used for testing)
        i = options["variant"] if options and "variant" in options else self.rng.integers(len(self.variants))
        self.apply(self.variants[i])
        o, info = self.env.reset(seed=seed)
        return self.obs(o), info

    def step(self, a):
        o, r, term, trunc, info = self.env.step(a)
        return self.obs(o), r, term, trunc, info
