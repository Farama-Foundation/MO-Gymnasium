import copy
import pickle
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pygame
import pytest
from gymnasium.envs.registration import EnvSpec
from gymnasium.utils.env_checker import check_env, data_equivalence
from gymnasium.utils.env_match import check_environments_match

import mo_gymnasium as mo_gym
from mo_gymnasium.envs.four_room.four_room import MAZE as FOUR_ROOM_MAZE


all_testing_env_specs = []
for env_spec in gym.envs.registry.values():
    if type(env_spec.entry_point) is not str:
        continue

    # collect MO Gymnasium envs
    if env_spec.entry_point.split(".")[0] == "mo_gymnasium" and "mario" not in env_spec.id:
        all_testing_env_specs.append(env_spec)


def test_mario_gymnasium_api():
    """Check the optional backend's API without starting an emulator."""
    pytest.importorskip("gym_super_mario_bros")
    from gym_super_mario_bros import SuperMarioBrosEnv

    from mo_gymnasium.envs.mario.mario import MOSuperMarioBros

    with patch.object(SuperMarioBrosEnv, "__init__", autospec=True, return_value=None) as init:
        env = MOSuperMarioBros(render_mode="rgb_array")
        init.assert_called_once_with(env, lost_levels=False, target=None, render_mode="rgb_array")
    env.render_mode = "rgb_array"
    frame = np.zeros(env.observation_space.shape, dtype=np.uint8)
    with patch.object(SuperMarioBrosEnv, "reset", autospec=True, return_value=(frame, {"life": 2})) as reset:
        obs, info = env.reset(seed=42, options={})
        reset.assert_called_once_with(env, seed=42, options={})
        assert obs is frame and info["life"] == 2
    data = dict(flag_get=False, x_pos=1, time=400, life=2, coins=0, score=0)
    with patch.object(SuperMarioBrosEnv, "step", autospec=True, return_value=(frame, 0, False, True, data)):
        obs, reward, terminated, truncated, _ = env.step(0)
        assert obs is frame and not terminated and truncated
        assert env.reward_space.contains(reward)
    with patch.object(SuperMarioBrosEnv, "render", autospec=True, return_value=frame):
        assert env.render() is frame


def test_minecart_rgb_observations_do_not_share_pixels():
    """Idle steps return independent observations even when the image is cached."""
    env = mo_gym.make("minecart-rgb-v0")
    try:
        initial_obs, _ = env.reset(seed=0)
        first_obs, _, _, _, _ = env.step(5)  # Idle without redrawing the cached image.
        second_obs, _, _, _, _ = env.step(5)
        expected = initial_obs.copy()
        np.testing.assert_array_equal(first_obs, expected)
        np.testing.assert_array_equal(second_obs, expected)
        first_obs[:] = 0
        np.testing.assert_array_equal(initial_obs, expected)
        np.testing.assert_array_equal(second_obs, expected)
        np.testing.assert_array_equal(env.unwrapped.get_state(update=False), expected)
    finally:
        env.close()


def test_minecart_mined_ore_follows_reset_seed():
    """The resources drawn by MINE come from the seeded env.np_random, not the global numpy RNG."""
    # Accelerate along the start heading to the mine at (0.84, 0.84), coast, brake inside its
    # radius, then mine. Actions: ACT_MINE, ACT_LEFT, ACT_RIGHT, ACT_ACCEL, ACT_BRAKE, ACT_NONE = range(6).
    plan = [3, 3, 3, 5, 5, 4] + [0] * 3

    def rollout():
        env = mo_gym.make("minecart-v0")
        obs, _ = env.reset(seed=42)
        trace = [obs]
        for action in plan:
            obs, reward, _, _, _ = env.step(action)
            trace.append(obs)
            trace.append(reward)
        env.close()
        return trace

    first, second = rollout(), rollout()
    assert np.any(first[-2][-2:] > 0), "the plan must mine something"
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_four_room_start_cell_follows_reset_seed():
    """With several start cells, reset(seed=...) picks the same one every time."""
    maze = FOUR_ROOM_MAZE.copy()
    maze[12, 1:6] = "_"

    def start(env, seed):
        return tuple(env.reset(seed=seed)[0][:2].tolist())

    for seed in range(5):
        envs = [mo_gym.make("four-room-v0", maze=maze) for _ in range(2)]
        starts = [start(env, seed) for env in envs for _ in range(3)]
        assert len(set(starts)) == 1
    # the seed does select among the start cells
    env = mo_gym.make("four-room-v0", maze=maze)
    assert len({start(env, seed) for seed in range(20)}) > 1


def test_four_room_default_observation_space_is_unchanged():
    """The default maze keeps its observation space."""
    env = mo_gym.make("four-room-v0").unwrapped
    assert env.observation_space.shape == (14,)
    np.testing.assert_array_equal(env.observation_space.low, np.zeros(14))
    np.testing.assert_array_equal(env.observation_space.high, 13 * np.ones(14))


def test_four_room_wide_maze_observations_stay_in_observation_space():
    """A wide custom maze keeps the column coordinate inside the observation space."""
    maze = np.array(
        [
            [" ", " ", " ", " ", " ", " ", " ", " ", " ", " ", " ", " ", "G"],
            [" ", "1", " ", " ", "X", " ", "2", " ", " ", "X", " ", "3", " "],
            ["_", " ", " ", " ", " ", " ", " ", " ", " ", " ", " ", " ", " "],
        ]
    )
    env = mo_gym.make("four-room-v0", maze=maze)
    space = env.observation_space
    assert space.high[0] == 3 and space.high[1] == 13
    obs, _ = env.reset(seed=0)
    assert obs in space
    env.action_space.seed(0)
    max_col = 0
    for _ in range(2000):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert obs in space
        max_col = max(max_col, obs[1])
        if terminated or truncated:
            obs, _ = env.reset()
            assert obs in space
    assert max_col >= 3, "the rollout must reach columns beyond the row count"


@pytest.mark.parametrize("digit", ["0", "4", "9"])
def test_four_room_unsupported_shape_digit_raises_value_error(digit):
    """A shape digit without a reward component is rejected when the env is built."""
    maze = FOUR_ROOM_MAZE.copy()
    maze[1, 1] = digit
    with pytest.raises(ValueError, match="only 1, 2 and 3"):
        mo_gym.make("four-room-v0", maze=maze)


@pytest.mark.parametrize(
    "spec",
    all_testing_env_specs,
    ids=[spec.id for spec in all_testing_env_specs],
)
def test_all_env_api(spec):
    """Check that all environments pass the environment checker."""
    env = mo_gym.make(spec.id)
    env = mo_gym.wrappers.LinearReward(env)
    check_env(env, skip_render_check=True)
    _test_reward_bounds(env.unwrapped)
    _test_pickle_env(env)


@pytest.mark.parametrize("spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs])
def test_all_env_passive_env_checker(spec):
    env = mo_gym.make(spec.id)
    env.reset()
    env.step(env.action_space.sample())
    env.close()


@pytest.mark.parametrize(
    "gym_id, mo_gym_id",
    [
        ("MountainCar-v0", "mo-mountaincar-v0"),
        ("MountainCarContinuous-v0", "mo-mountaincarcontinuous-v0"),
        ("LunarLander-v3", "mo-lunar-lander-v3"),
        # ("Reacher-v4", "mo-reacher-v4"),  # use a different model and action space
        ("Hopper-v4", "mo-hopper-v4"),
        ("HalfCheetah-v4", "mo-halfcheetah-v4"),
        ("Walker2d-v4", "mo-walker2d-v4"),
        ("Ant-v4", "mo-ant-v4"),
        ("Swimmer-v4", "mo-swimmer-v4"),
        ("Humanoid-v4", "mo-humanoid-v4"),
    ],
)
def test_gymnasium_equivalence(gym_id, mo_gym_id, num_steps=100, seed=123):
    env = gym.make(gym_id)
    mo_env = mo_gym.wrappers.LinearReward(mo_gym.make(mo_gym_id))

    # for float rewards, then precision becomes an issue
    env = gym.wrappers.TransformReward(env, lambda reward: round(reward, 4))
    mo_env = gym.wrappers.TransformReward(mo_env, lambda reward: round(reward, 4))

    check_environments_match(env, mo_env, num_steps=num_steps, seed=seed, skip_rew=True, info_comparison="keys-superset")


# Note that this precludes running this test in multiple threads.
# However, we probably already can't do multithreading due to some environments.
SEED = 0
NUM_STEPS = 50


@pytest.mark.parametrize(
    "env_spec",
    all_testing_env_specs,
    ids=[env.id for env in all_testing_env_specs],
)
def test_env_determinism_rollout(env_spec: EnvSpec):
    """Run a rollout with two environments and assert equality.
    This test run a rollout of NUM_STEPS steps with two environments
    initialized with the same seed and assert that:
    - observation after first reset are the same
    - same actions are sampled by the two envs
    - observations are contained in the observation space
    - obs, rew, done and info are equals between the two envs
    """
    # Don't check rollout equality if it's a nondeterministic environment.
    if env_spec.nondeterministic is True:
        return

    env_1 = mo_gym.make(env_spec.id)
    env_2 = mo_gym.make(env_spec.id)
    env_1 = mo_gym.wrappers.LinearReward(env_1)
    env_2 = mo_gym.wrappers.LinearReward(env_2)

    initial_obs_1, initial_info_1 = env_1.reset(seed=SEED)
    initial_obs_2, initial_info_2 = env_2.reset(seed=SEED)
    assert_equals(initial_obs_1, initial_obs_2)

    env_1.action_space.seed(SEED)

    for time_step in range(NUM_STEPS):
        # We don't evaluate the determinism of actions
        action = env_1.action_space.sample()

        obs_1, rew_1, terminated_1, truncated_1, info_1 = env_1.step(action)
        obs_2, rew_2, terminated_2, truncated_2, info_2 = env_2.step(action)

        assert_equals(obs_1, obs_2, f"[{time_step}] ")
        assert env_1.observation_space.contains(obs_1)  # obs_2 verified by previous assertion

        assert rew_1 == rew_2, f"[{time_step}] reward 1={rew_1}, reward 2={rew_2}"
        assert terminated_1 == terminated_2, f"[{time_step}] done 1={terminated_1}, done 2={terminated_2}"
        assert truncated_1 == truncated_2, f"[{time_step}] done 1={truncated_1}, done 2={truncated_2}"
        assert_equals(info_1, info_2, f"[{time_step}] ")

        if terminated_1 or truncated_1:  # terminated_2, truncated_2 verified by previous assertion
            env_1.reset(seed=SEED)
            env_2.reset(seed=SEED)

    env_1.close()
    env_2.close()


def _test_reward_bounds(env: gym.Env):
    """Test that the reward bounds are respected."""
    assert env.unwrapped.reward_dim is not None
    assert env.unwrapped.reward_space is not None
    env.reset()
    for _ in range(NUM_STEPS):
        action = env.action_space.sample()
        _, reward, terminated, truncated, _ = env.step(action)
        assert env.unwrapped.reward_space.contains(reward)
        if terminated or truncated:
            env.reset()


def _test_pickle_env(env: gym.Env):
    pickled_env = pickle.loads(pickle.dumps(env))

    data_equivalence(env.reset(), pickled_env.reset())

    action = env.action_space.sample()
    data_equivalence(env.step(action), pickled_env.step(action))
    env.close()
    pickled_env.close()


def assert_equals(a, b, prefix=None):
    """Assert equality of data structures `a` and `b`.
    Args:
        a: first data structure
        b: second data structure
        prefix: prefix for failed assertion message for types and dicts
    """
    assert type(a) is type(b), f"{prefix}Differing types: {a} and {b}"
    if isinstance(a, dict):
        assert list(a.keys()) == list(b.keys()), f"{prefix}Key sets differ: {a} and {b}"

        for k in a.keys():
            v_a = a[k]
            v_b = b[k]
            assert_equals(v_a, v_b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, tuple):
        for elem_from_a, elem_from_b in zip(a, b):
            assert_equals(elem_from_a, elem_from_b)
    else:
        assert a == b


def test_ccs_dst():
    env = mo_gym.make("deep-sea-treasure-v0")

    # Known for gamma=0.99
    known_ccs = [
        np.array([0.7, -1.0]),
        np.array([8.037, -2.97]),
        np.array([11.0469, -4.901]),
        np.array([13.181, -6.793]),
        np.array([14.074, -7.726]),
        np.array([14.856, -8.648]),
        np.array([17.3731, -12.2479]),
        np.array([17.814, -13.125]),
        np.array([19.073, -15.706]),
        np.array([19.778, -17.383]),
    ]

    discounted_front = env.unwrapped.pareto_front(gamma=0.99)
    for desired, actual in zip(known_ccs, discounted_front):
        np.testing.assert_array_almost_equal(desired, actual, decimal=2)


def test_ccs_dst_no_discount():
    env = mo_gym.make("deep-sea-treasure-v0")

    known_ccs = mo_gym.envs.deep_sea_treasure.deep_sea_treasure.CONVEX_FRONT

    discounted_front = env.unwrapped.pareto_front(gamma=1.0)
    for desired, actual in zip(known_ccs, discounted_front):
        np.testing.assert_array_almost_equal(desired, actual, decimal=2)


def test_concave_pf_dst():
    env = mo_gym.make("deep-sea-treasure-concave-v0")

    # Known for gamma=0.99
    gamma = 0.99
    known_pf = [
        np.array([1.0, -1.0]),
        np.array([2.0 * gamma**2, -2.97]),
        np.array([3.0 * gamma**4, -4.901]),
        np.array([5.0 * gamma**6, -6.793]),
        np.array([8.0 * gamma**7, -7.726]),
        np.array([16.0 * gamma**8, -8.648]),
        np.array([24.0 * gamma**12, -12.2479]),
        np.array([50.0 * gamma**13, -13.125]),
        np.array([74.0 * gamma**16, -15.706]),
        np.array([124.0 * gamma**18, -17.383]),
    ]

    discounted_front = env.unwrapped.pareto_front(gamma=0.99)
    for desired, actual in zip(known_pf, discounted_front):
        np.testing.assert_array_almost_equal(desired, actual, decimal=2)


def test_concave_pf_dst_no_discount():
    env = mo_gym.make("deep-sea-treasure-concave-v0")

    known_pf = mo_gym.envs.deep_sea_treasure.deep_sea_treasure.CONCAVE_FRONT

    discounted_front = env.unwrapped.pareto_front(gamma=1.0)
    for desired, actual in zip(known_pf, discounted_front):
        np.testing.assert_array_almost_equal(desired, actual, decimal=2)


@pytest.mark.parametrize("env_id", ["deep-sea-treasure-v0", "deep-sea-treasure-concave-v0", "deep-sea-treasure-mirrored-v0"])
def test_dst_float_state_in_observation_space(env_id):
    env = mo_gym.make(env_id, float_state=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)

    # Walk along the surface to the far right of the map, then down the last column.
    for action in [3] * 25 + [1] * 15:
        obs, _, terminated, _, _ = env.step(action)
        assert env.observation_space.contains(obs), obs
        if terminated:
            break

    # The walk ends in the bottom right cell, which is exactly the upper bound.
    np.testing.assert_array_equal(obs, env.observation_space.high)


def test_pf_fruit_tree():
    env = mo_gym.make("fruit-tree-v0")
    depth = 6

    known_pf = np.array(mo_gym.envs.fruit_tree.fruit_tree.FRUITS[str(depth)]) * (0.99 ** (depth - 1))

    discounted_front = env.unwrapped.pareto_front(gamma=0.99)
    for desired, actual in zip(known_pf, discounted_front):
        np.testing.assert_array_almost_equal(desired, actual, decimal=2)


def test_pf_fruit_tree_no_discount():
    env = mo_gym.make("fruit-tree-v0")
    depth = 6

    known_pf = mo_gym.envs.fruit_tree.fruit_tree.FRUITS[str(depth)]

    discounted_front = env.unwrapped.pareto_front(gamma=1.0)
    for desired, actual in zip(known_pf, discounted_front):
        np.testing.assert_array_almost_equal(desired, actual, decimal=2)


@pytest.mark.parametrize("gamma", [0.99, 0.9])
@pytest.mark.parametrize(
    "actions, expected_undiscounted",
    [
        # up, up, right, right, up to the diamond; down, left, left, down, down home: 10 steps
        ([0, 0, 3, 3, 0, 1, 2, 2, 1, 1], [0.0, 0.0, 1.0]),
        # up, up, left, up, up, right to the gold; left, down, down, right, down, down home: 12 steps
        ([0, 0, 2, 0, 0, 3, 2, 1, 1, 3, 1, 1], [0.0, 1.0, 0.0]),
        # right, right, up, up, up to the diamond; left, down, left, left, up, up, right to the gold;
        # left, down, down, right, down, down home: 18 steps
        ([3, 3, 0, 0, 0, 2, 1, 2, 2, 0, 0, 3, 2, 1, 1, 3, 1, 1], [0.0, 1.0, 1.0]),
    ],
    ids=["diamond", "gold", "both"],
)
def test_pf_resource_gathering_matches_recorded_return(actions, expected_undiscounted, gamma):
    # These policies never enter an enemy cell, so their return is deterministic: the reward
    # arrives on the last step and is discounted by gamma ** (len(actions) - 1).
    env = mo_gym.wrappers.MORecordEpisodeStatistics(mo_gym.make("resource-gathering-v0"), gamma=gamma)
    env.reset(seed=0)
    for action in actions:
        _, _, terminated, _, info = env.step(action)
    assert terminated

    expected = np.array(expected_undiscounted) * gamma ** (len(actions) - 1)
    np.testing.assert_allclose(info["episode"]["dr"], expected, rtol=1e-6)

    discounted_front = env.unwrapped.pareto_front(gamma=gamma)
    assert any(np.allclose(point, expected) for point in discounted_front), f"{expected} not in {discounted_front}"


@pytest.mark.parametrize(
    "env_id",
    [
        "mo-mountaincar-v0",
        "mo-mountaincar-3d-v0",
        "mo-mountaincar-timemove-v0",
        "mo-mountaincar-timespeed-v0",
    ],
)
def test_mountaincar_terminal_reward_in_space(env_id):
    """The time penalty is 0 on the goal step, so that vector must sit in reward_space."""
    env = mo_gym.make(env_id)
    env.reset(seed=0)
    env.unwrapped.state = (env.unwrapped.goal_position, 0.07)
    _, reward, terminated, _, _ = env.step(1)
    assert terminated
    assert env.unwrapped.reward_space.contains(reward)
    env.close()


@pytest.mark.parametrize(
    "env_id, kwargs, attribute, expected",
    [
        ("water-reservoir-v0", {"initial_state": np.array([10.0], dtype=np.float32)}, "initial_state", np.array([10.0])),
        ("fruit-tree-v0", {"depth": 5, "render_mode": "rgb_array"}, "render_mode", "rgb_array"),
    ],
)
@pytest.mark.parametrize("clone", [lambda env: pickle.loads(pickle.dumps(env)), copy.deepcopy], ids=["pickle", "deepcopy"])
def test_ezpickle_keeps_every_argument(env_id, kwargs, attribute, expected, clone):
    """A pickled or deep-copied env must be rebuilt with the arguments it was created with."""
    env = mo_gym.make(env_id, **kwargs).unwrapped
    copied = clone(env)
    np.testing.assert_array_equal(getattr(copied, attribute), expected)


@pytest.mark.parametrize("other_id", ["mo_gymnasium:resource-gathering-v0", "CartPole-v1"])
@pytest.mark.parametrize("font_reinitialized", [False, True])
@pytest.mark.parametrize("env_id", ["fruit-tree-v0", "water-reservoir-v0"])
def test_render_text_after_closing_another_env(env_id, font_reinitialized, other_id):
    """Closing another env calls `pygame.quit`, which must not break an env that draws text."""
    env = mo_gym.make(env_id, render_mode="rgb_array")
    env.reset(seed=0)
    env.step(env.action_space.sample())
    expected = env.render()

    other = mo_gym.make(other_id, render_mode="rgb_array")
    other.reset(seed=0)
    other.render()
    other.close()
    if font_reinitialized:  # as done by the next env that draws text
        pygame.font.init()

    np.testing.assert_array_equal(env.render(), expected)
    env.close()


@pytest.mark.parametrize("env_id", ["fruit-tree-v0", "water-reservoir-v0"])
def test_render_keeps_a_custom_font(env_id):
    """A font set by the user stays in use. It only needs a `render` method."""

    class RedFont:
        def __init__(self, font):
            self.font = font

        def render(self, text, antialias, color):
            return self.font.render(text, antialias, (255, 0, 0))

    env = mo_gym.make(env_id, render_mode="rgb_array")
    env.reset(seed=0)
    env.step(env.action_space.sample())
    default = env.render()
    env.unwrapped.font = custom = RedFont(env.unwrapped.font)
    assert not np.array_equal(env.render(), default)
    assert env.unwrapped.font is custom
    env.close()
