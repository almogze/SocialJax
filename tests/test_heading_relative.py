"""Moves follow the agent's heading and the view is the same for every heading (Melting Pot behaviour).

In Harvest, Clean Up, Gift, Mushrooms and Coop Mining (branch sj-v4-egocentric):
  * forward / backward / strafe left / strafe right move the agent relative to the way it faces, as
    in Melting Pot (SocialJax as released moved it in fixed map directions whatever its heading);
  * the agent's view always shows it at the same spot, row 9 and column 5 of the 11 x 11 view, facing
    the top: 9 rows ahead, 1 behind, 5 columns to each side (the released rotation left the view upside
    down for two of the four headings in the first four envs, and Coop's crop was centred);
  * so each move action goes the same way in the agent's own picture for every heading, and a turn
    brings the cell that was on that side to the cell just ahead.
Coop Mining keeps a constructor switch heading_relative (default True; False is the released code); the
other four envs have no switch, and the released behaviour is on sj-v3 (fd1598e).

Method: put agent 0 in a cleared 7 x 7 patch with a chosen heading, then (a) place a wall marker on a
map cell and find the one view cell that changes, and (b) step one action and read the new cell.
The four envs other than Coop build their observation function inside the constructor without exposing
it; the test takes it from the closure of their step function (a step would not do: apple regrowth can
overwrite the marker).

Run with pytest, or standalone (prints the per-heading table):
  export PYTHONPATH=$PWD:$PYTHONPATH
  JAX_PLATFORMS=cpu python tests/test_heading_relative.py
"""

import importlib
import inspect

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import socialjax

ENVS = {
    # env id: (module, number of agents MARP runs it with, move action names)
    "harvest_common_open": ("socialjax.environments.common_harvest.harvest_open", 7, ("up", "down", "left", "right")),
    "clean_up": ("socialjax.environments.cleanup.clean_up", 7, ("up", "down", "left", "right")),
    "gift": ("socialjax.environments.gift.gift", 6, ("up", "down", "left", "right")),
    "mushrooms": ("socialjax.environments.mushrooms.mushrooms", 6, ("up", "down", "left", "right")),
    "coop_mining": ("socialjax.environments.coop_mining.coop_mining", 7,
                    ("forward", "backward", "step_left", "step_right")),
}
MOVE_ROLES = ("forward", "backward", "strafe_left", "strafe_right")
VIEW_DELTA = {"forward": (-1, 0), "backward": (1, 0), "strafe_left": (0, -1), "strafe_right": (0, 1)}
AGENT_SPOT = (9, 5)
# cells probed on each side (the view keeps only 1 row behind the agent)
DISTANCES = {"forward": (1, 2, 3), "backward": (1,), "strafe_left": (1, 2), "strafe_right": (1, 2)}
CLEAR = 3

_cache = {}


def make(env_id, heading_relative):
    """(module, env, reset state), or None when the env has no switch and the released setting is asked for."""
    key = (env_id, heading_relative)
    if key not in _cache:
        mod_name, n, _ = ENVS[env_id]
        mod = importlib.import_module(mod_name)
        kwargs = dict(num_agents=n, shared_rewards=False)
        cls = type(socialjax.make(env_id, **kwargs))
        if "heading_relative" in inspect.signature(cls.__init__).parameters:
            kwargs["heading_relative"] = heading_relative
        elif not heading_relative:
            _cache[key] = None
            return None
        env = socialjax.make(env_id, **kwargs)
        _, state = env.reset(jax.random.PRNGKey(0))
        _cache[key] = (mod, env, state)
    return _cache[key]


def obs_of(env, state):
    """Agent 0's observation of `state`, from the env's own observation function."""
    f = getattr(env, "_get_obs", None)
    if f is None:
        try:
            return onp.asarray(env.get_obs(state))[0]
        except NotImplementedError:
            step = getattr(env.step_env, "__wrapped__", env.step_env)
            f = inspect.getclosurevars(step).nonlocals["_get_obs"]
    return onp.asarray(f(state))[0]


def place(env_id, mod, env, state, d):
    """Agent 0 at the centre of a cleared patch, facing d; no other agent in the patch."""
    grid = onp.array(state.grid)
    locs = onp.array(state.agent_locs)
    rows, cols = grid.shape
    others = {(int(r), int(c)) for r, c, _ in locs[1:]}
    centre = None
    for r0 in range(CLEAR + 1, rows - CLEAR - 1):
        for c0 in range(CLEAR + 1, cols - CLEAR - 1):
            if not any(abs(r - r0) <= CLEAR + 1 and abs(c - c0) <= CLEAR + 1 for r, c in others):
                centre = (r0, c0)
                break
        if centre:
            break
    assert centre is not None, f"{env_id}: no free patch"
    r0, c0 = centre
    code0 = len(mod.Items)
    if env_id == "coop_mining":
        occ = onp.array(state.occupant_grid)
        occ[locs[0, 0], locs[0, 1]] = 0
        grid[r0 - CLEAR:r0 + CLEAR + 1, c0 - CLEAR:c0 + CLEAR + 1] = 0
        occ[r0, c0] = code0
    else:
        grid[locs[0, 0], locs[0, 1]] = 0
        grid[r0 - CLEAR:r0 + CLEAR + 1, c0 - CLEAR:c0 + CLEAR + 1] = 0
        grid[r0, c0] = code0
    locs[0] = (r0, c0, d)
    new = state.replace(grid=jnp.asarray(grid, dtype=state.grid.dtype),
                        agent_locs=jnp.asarray(locs, dtype=state.agent_locs.dtype))
    if env_id == "coop_mining":
        new = new.replace(occupant_grid=jnp.asarray(occ, dtype=state.occupant_grid.dtype))
    if hasattr(new, "reborn_locs"):
        new = new.replace(reborn_locs=new.agent_locs)
    return new, (r0, c0)


def view_cell(env, mod, state, cell):
    """Where map cell `cell` appears in agent 0's view (row, col)."""
    base = obs_of(env, state)
    grid = onp.array(state.grid)
    grid[cell] = int(mod.Items.wall)
    marked = obs_of(env, state.replace(grid=jnp.asarray(grid, dtype=state.grid.dtype)))
    diff = onp.argwhere(onp.any(base != marked, axis=-1))
    assert len(diff) == 1, f"marker at {cell} changed {len(diff)} view cells"
    return tuple(int(x) for x in diff[0])


def turn_left_sign(mod):
    return int(onp.asarray(mod.ROTATIONS)[int(mod.Actions.turn_left)][2])


def map_step(mod, d):
    return tuple(int(x) for x in onp.asarray(mod.STEP)[d % 4][:2])


def expected_map_steps(mod, d):
    s = turn_left_sign(mod)
    return {"forward": map_step(mod, d), "backward": map_step(mod, d + 2),
            "strafe_left": map_step(mod, d + s), "strafe_right": map_step(mod, d - s)}


def probe(env_id, heading_relative, d):
    """For heading d: view cells of the cells ahead/behind/left/right, each move's map step and where its
    destination appears in the view, and where the side cells appear after a turn."""
    mod, env, state0 = make(env_id, heading_relative)
    state, (r0, c0) = place(env_id, mod, env, state0, d)
    exp = expected_map_steps(mod, d)
    sides = {}
    for role in MOVE_ROLES:
        dr, dc = exp[role]
        for k in DISTANCES[role]:
            sides[(role, k)] = view_cell(env, mod, state, (r0 + k * dr, c0 + k * dc))
    names = ENVS[env_id][2]
    stay = int(mod.Actions.stay)
    moves = {}
    for role, name in zip(MOVE_ROLES, names):
        acts = [jnp.array(stay)] * env.num_agents
        acts[0] = jnp.array(int(getattr(mod.Actions, name)))
        _, after, *_ = env.step_env(jax.random.PRNGKey(1), state, acts)
        r1, c1 = (int(x) for x in onp.asarray(after.agent_locs)[0][:2])
        moves[role] = ((r1 - r0, c1 - c0), view_cell(env, mod, state, (r1, c1)))
    turns = {}
    for name, side in (("turn_left", "strafe_left"), ("turn_right", "strafe_right")):
        acts = [jnp.array(stay)] * env.num_agents
        acts[0] = jnp.array(int(getattr(mod.Actions, name)))
        _, after, *_ = env.step_env(jax.random.PRNGKey(1), state, acts)
        dr, dc = exp[side]
        turns[name] = view_cell(env, mod, after, (r0 + dr, c0 + dc))
    return sides, moves, exp, turns


def check_env(env_id):
    for d in range(4):
        sides, moves, exp, turns = probe(env_id, True, d)
        ar, ac = AGENT_SPOT
        for role, (vr, vc) in VIEW_DELTA.items():
            for k in DISTANCES[role]:
                assert sides[(role, k)] == (ar + k * vr, ac + k * vc), (env_id, d, role, k, sides[(role, k)])
            step, seen = moves[role]
            assert step == exp[role], (env_id, d, role, step, exp[role])
            assert seen == (ar + vr, ac + vc), (env_id, d, role, seen)
        for name, seen in turns.items():  # the cell that was on that side is now just ahead
            assert seen == (ar - 1, ac), (env_id, d, name, seen)


def test_harvest():
    check_env("harvest_common_open")


def test_clean_up():
    check_env("clean_up")


def test_gift():
    check_env("gift")


def test_mushrooms():
    check_env("mushrooms")


def test_coop_mining():
    check_env("coop_mining")


def test_released_setting_moves_in_map_directions():
    """heading_relative=False, where an env has the switch, is the released code: one map step per move
    action, whatever the heading."""
    checked = 0
    for env_id in ENVS:
        if make(env_id, False) is None:
            continue
        steps = {role: set() for role in MOVE_ROLES}
        for d in range(4):
            _, moves, _, _ = probe(env_id, False, d)
            for role in MOVE_ROLES:
                steps[role].add(moves[role][0])
        assert all(len(s) == 1 for s in steps.values()), (env_id, steps)
        checked += 1
    if not checked:
        pytest.skip("no env here has the heading_relative switch")


def table():
    for env_id in ENVS:
        print(f"\n{env_id}")
        for setting in (False, True):
            if make(env_id, setting) is None:
                continue
            for d in range(4):
                sides, moves, _, turns = probe(env_id, setting, d)
                ahead, behind = sides[("forward", 1)], sides[("backward", 1)]
                spot = ((ahead[0] + behind[0]) // 2, (ahead[1] + behind[1]) // 2)
                seen = {name: (moves[role][1][0] - spot[0], moves[role][1][1] - spot[1])
                        for role, name in zip(MOVE_ROLES, ENVS[env_id][2])}
                print(f"  heading_relative={setting!s:5} heading {d}: agent at view {spot}, cell ahead at "
                      f"{ahead}; where each move action goes in the agent's own view (row, col): "
                      + ", ".join(f"{k} {v}" for k, v in seen.items())
                      + f"; after a turn the side cell is at {turns}")


if __name__ == "__main__":
    table()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"ok: {name}")
            except pytest.skip.Exception as e:
                print(f"skipped: {name} ({e})")
