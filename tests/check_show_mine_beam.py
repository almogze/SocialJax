"""Check for CoopMining(show_mine_beam=True), 3 Dec 2026.

Same keys and random actions with the switch off and on:
  1. the first 12 channels of every observation, the grid and the agent positions are identical (the switch only
     appends a channel);
  2. the beam map matches an independent numpy re-trace of each miner's beam (cells 1..3 in front, stopping after
     the struck ore and before any wall);
  3. in every miner's own view the cell in front of it is lit unless it is a wall, and the channel is all zero on
     steps where nobody mined;
  4. every ore that paid a reward (iron or gold) is lit on the global beam map.
Run: python tests/check_show_mine_beam.py [episodes] [steps]
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from socialjax.environments.coop_mining.coop_mining import CoopMining, Items, STEP, Actions

EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 3
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
N = 7
kw = dict(num_agents=N, shared_rewards=False, gold_reward_all_miners=True)
envs = {flag: CoopMining(show_mine_beam=flag, **kw) for flag in (False, True)}
steps = {flag: jax.jit(envs[flag].step_env) for flag in (False, True)}
beam_fn = jax.jit(envs[True]._mine_beam_grid)
STEP_NP = np.asarray(STEP)
rng = np.random.default_rng(0)
n_mine = n_lit_front = n_paid = 0
for ep in range(EPISODES):
    key = jax.random.PRNGKey(ep)
    key, k0 = jax.random.split(key)
    obs, st = {}, {}
    for f in (False, True):
        obs[f], st[f] = envs[f].reset(k0)
    assert obs[True].shape[-1] == obs[False].shape[-1] + 1 == 13, obs[True].shape
    assert np.array_equal(np.asarray(obs[True])[..., :12], np.asarray(obs[False]))
    assert not np.asarray(obs[True])[..., 12].any(), "beam lit at reset"
    for t in range(STEPS):
        key, k = jax.random.split(key)
        a = rng.integers(0, 8, N)
        a[rng.random(N) < 0.4] = int(Actions.mine)  # mine often
        acts = [jnp.array(x) for x in a]
        (o0, s0, r0, d0, i0) = steps[False](k, st[False], acts)
        (o1, s1, r1, d1, i1) = steps[True](k, st[True], acts)
        o0, o1 = np.asarray(o0), np.asarray(o1)
        assert np.array_equal(o1[..., :12], o0), (ep, t, "first 12 channels differ")
        assert np.array_equal(np.asarray(s0.grid), np.asarray(s1.grid)), (ep, t, "grids differ")
        assert np.array_equal(np.asarray(s0.agent_locs), np.asarray(s1.agent_locs)), (ep, t, "positions differ")
        # 2. independent re-trace
        grid = np.asarray(s1.grid)
        locs = np.asarray(s1.agent_locs)
        hit = np.asarray(s1.last_mined_positions)
        ref = np.zeros_like(grid, dtype=np.int8)
        for i in range(N):
            if a[i] != int(Actions.mine):
                continue
            r, c, o = locs[i]
            dr, dc = STEP_NP[o][:2]
            for kk in range(1, 4):
                rr, cc = r + dr * kk, c + dc * kk
                if not (0 <= rr < grid.shape[0] and 0 <= cc < grid.shape[1]) or grid[rr, cc] == Items.wall:
                    break
                ref[rr, cc] = 1
                if hit[i, 0] >= 0 and (rr, cc) == (hit[i, 0], hit[i, 1]):
                    break
        beam = np.asarray(beam_fn(s1))
        assert np.array_equal(beam, ref), (ep, t, np.argwhere(beam != ref))
        # 3. own view
        ch = o1[..., 12]
        if not (a == int(Actions.mine)).any():
            assert not ch.any(), (ep, t, "beam lit with no miner")
        for i in range(N):
            if a[i] != int(Actions.mine):
                continue
            n_mine += 1
            me = np.argwhere(o1[i, :, :, 6] > 0)
            assert len(me) == 1, (ep, t, i, me)
            fr, fc = me[0][0] - 1, me[0][1]  # the view faces up
            if o1[i, fr, fc, 0] == 0:  # not a wall
                assert ch[i, fr, fc] == 1, (ep, t, i, "front cell not lit")
                n_lit_front += 1
        # 4. paid ores are lit
        paid = (np.asarray(i1["mining_iron"]).reshape(-1) > 0) | (np.asarray(i1["mining_gold"]).reshape(-1) > 0)
        for i in np.flatnonzero(paid):
            if hit[i, 0] >= 0 and a[i] == int(Actions.mine):
                assert beam[hit[i, 0], hit[i, 1]] == 1, (ep, t, i, "paid ore not lit")
                n_paid += 1
        st = {False: s0, True: s1}
print(f"OK: {EPISODES} episodes x {STEPS} steps; {n_mine} mine presses ({n_lit_front} with a lit front cell), "
      f"{n_paid} paid strikes lit; first 12 channels, grids and positions identical with the switch off")
assert n_paid > 0, "no paid strike: run more steps"
