# purejaxrl: compatibility copy

Upstream: https://github.com/luchris429/purejaxrl, pinned at commit
`31756b197773a52db763fdbe6d635e4b46522a73` (2024-09-09). Licence: Apache-2.0 (see `LICENSE`).
Branch `compat-jax012` holds the smallest changes needed to run on current JAX. See them with
`git diff 31756b1`.

Cite as: C. Lu, J. Kuba, A. Letcher, L. Metz, C. Schroeder de Witt, J. Foerster,
"Discovered Policy Optimisation", NeurIPS 2022 (arXiv:2210.05639).

## Changes (behaviour unchanged)

| File | Change | Why |
|---|---|---|
| `purejaxrl/dqn.py` | `jax.tree_map` -> `jax.tree.map` | `jax.tree_map` removed in JAX 0.6+ |
| `purejaxrl/dqn.py` | print final mean return after training | upstream logs only to wandb; needed to check the run |
| `purejaxrl/ppo_rnn.py` | `nn.GRUCell(features=...)`; `initialize_carry` returns `jnp.zeros((batch, hidden))` (what the removed static flax call returned; keeps the cell named `GRUCell_0`, so the same key gives the same weights as upstream) | flax >= 0.8 API |
| `purejaxrl/ppo_minigrid.py` | removed a stray `import pdb; pdb.set_trace()` | upstream debugging leftover; blocks the run |
| `purejaxrl/experimental/s5/s5.py` | `np.DeviceArray` -> `jax.Array` | `DeviceArray` removed in JAX 0.4.x |
| environment | `mujoco==3.3.7` | brax 0.14.2 fails on mujoco 4.x |

## Verified runs (NVIDIA GB10 GPU, default upstream configs, wall time incl. compile)

| Script | Env | Steps | Final return | Wall time |
|---|---|---|---|---|
| `ppo.py` | CartPole-v1 | 0.5M | 500 | 14.9 s |
| `ppo_rnn.py` | CartPole-v1 (GRU) | 0.5M | 500 | 78.4 s |
| `dqn.py` | CartPole-v1 | 0.5M | 500 | 9.5 s |
| `ppo_minigrid.py` | Navix-DoorKey-5x5 | 1M | 0-1 (sparse) | 16.4 s |
| `ppo_continuous_action.py` | brax hopper | 50M | ~2510 | 145.6 s |
| `dpo_continuous_action.py` | brax hopper | 50M | ~2390 | 147.6 s |
| `experimental/s5/ppo_s5.py` | CartPole-v1 (S5) | 0.5M | 500 | 163.8 s |

Run with `WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false` from inside `purejaxrl/`.

## Known upstream bug (not changed here, fixed in `jres.algos.dqn` through its loop `jres/core/offpolicy.py`)

`purejaxrl/dqn.py` sets `rng = jax.random.PRNGKey(0)` inside `train(rng)` to build the replay
buffer, which overwrites the training key. Every seed in `jax.vmap(train)` then gets the same
initial network weights and the same exploration noise; only the env resets differ. Checked on
On the GPU machine: with 3 vmapped seeds and no learning, the first-layer kernels are identical across seeds.
This copy keeps upstream behaviour so that comparisons are against the original code.
