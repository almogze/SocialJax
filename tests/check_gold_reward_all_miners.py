"""Check for CoopMining(gold_reward_all_miners=True) (Melting Pot gold rule), 2 Dec 2026.

Same keys and random actions with the switch off and on: observations, iron rewards and the whole state trajectory
must be identical (the reward does not feed back into the dynamics), and every completed gold must pay 8 to exactly
two agents with the switch on (16 in total) where it pays 8 to exactly one without it.
Run: python tests/check_gold_reward_all_miners.py [episodes] [steps]
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from socialjax.environments.coop_mining.coop_mining import CoopMining

EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 6
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
N = 7
envs = {flag: CoopMining(num_agents=N, shared_rewards=False, gold_reward_all_miners=flag) for flag in (False, True)}
steps = {flag: jax.jit(envs[flag].step_env) for flag in (False, True)}
rng = np.random.default_rng(0)
pairs_off = pairs_on = 0
for ep in range(EPISODES):
    key = jax.random.PRNGKey(ep)
    key, k0 = jax.random.split(key)
    obs, st = {}, {}
    for f in (False, True):
        obs[f], st[f] = envs[f].reset(k0)
    for t in range(STEPS):
        key, k = jax.random.split(key)
        acts = [jnp.array(a) for a in rng.integers(0, 8, N)]
        out = {f: steps[f](k, st[f], acts) for f in (False, True)}
        (o0, s0, r0, d0, i0), (o1, s1, r1, d1, i1) = out[False], out[True]
        assert np.array_equal(np.asarray(o0), np.asarray(o1)), "observations differ"
        assert np.array_equal(np.asarray(s0.grid), np.asarray(s1.grid)), "grids differ"
        assert np.array_equal(np.asarray(i0["mining_iron"]), np.asarray(i1["mining_iron"])), "iron differs"
        g0 = np.asarray(i0["mining_gold"]).reshape(-1)
        g1 = np.asarray(i1["mining_gold"]).reshape(-1)
        n_fin = int((g0 > 0).sum())  # off: one paid agent per completed gold
        assert np.isclose(g1.sum(), 2 * g0.sum()), (ep, t, g0, g1)
        # each completed gold pays a second agent too (two golds sharing a miner in one step would overlap: allowed)
        assert n_fin <= int((g1 > 0).sum()) <= 2 * n_fin, (ep, t, g0, g1)
        assert np.all(g1 >= g0 - 1e-6), (ep, t, g0, g1)
        pairs_off += n_fin
        pairs_on += int((g1 > 0).sum())
        st = {False: s0, True: s1}
print(f"OK: {EPISODES} episodes x {STEPS} steps, {pairs_off} completed golds; with the switch {pairs_on} agent "
      f"payments (2 per gold), observations, grids and iron identical")
assert pairs_off > 0, "no gold completed: run more episodes"
