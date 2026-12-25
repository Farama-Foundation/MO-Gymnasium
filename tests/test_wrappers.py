import gymnasium as gym
import numpy as np
import pytest

import mo_gymnasium as mo_gym
from mo_gymnasium.wrappers import (
    LinearReward,
    MOClipReward,
    MOMaxAndSkipObservation,
    MONormalizeReward,
    MORecordEpisodeStatistics,
)


def test_linear_reward_info_does_not_share_weights():
    """Mutating returned weights must not affect scalarization or other steps."""
    env = LinearReward(mo_gym.make("deep-sea-treasure-v0"), weight=np.array([2.0, 3.0]))
    try:
        env.reset(seed=0)
        _, reward, _, _, first_info = env.step(3)
        assert reward == -3.0
        first_info["reward_weights"][:] = 0
        _, reward, _, _, second_info = env.step(3)
        assert reward == -3.0
        np.testing.assert_array_equal(env.w, [2.0, 3.0])
        np.testing.assert_array_equal(second_info["reward_weights"], [2.0, 3.0])
        env.w[:] = 1
        np.testing.assert_array_equal(second_info["reward_weights"], [2.0, 3.0])
    finally:
        env.close()


def go_to_8_3(env):
    """
    Goes to (8.2, -3) treasure, returns the rewards
    """
    env.reset()
    env.step(3)  # action: right, rewards: [0, -1]
    env.step(1)  # action: down, rewards: [0, -1]
    _, rewards, _, _, infos = env.step(1)  # action: down, rewards: [8.2, -1]
    return rewards, infos


def test_normalization_wrapper():
    # Watch out that the wrapper does not normalize the rewards to have a mean of 0 and std of 1
    # instead it smoothens the moving average of the rewards
    env = mo_gym.make("deep-sea-treasure-v0")
    norm_treasure_env = MONormalizeReward(env, idx=0)
    both_norm_env = MONormalizeReward(norm_treasure_env, idx=1)

    # No normalization
    env.reset(seed=0)
    _, rewards, _, _, _ = env.step(1)
    np.testing.assert_almost_equal(rewards, [0.7, -1.0], decimal=2)

    # Tests for both rewards normalized
    for i in range(30):
        go_to_8_3(both_norm_env)
    both_norm_env.reset(seed=0)
    _, rewards, _, _, _ = both_norm_env.step(1)  # down
    np.testing.assert_almost_equal(rewards, [0.18, -1.24], decimal=2)
    rewards, _ = go_to_8_3(both_norm_env)
    np.testing.assert_almost_equal(rewards, [2.13, -1.24], decimal=2)

    # Tests for only treasure normalized
    for i in range(30):
        go_to_8_3(norm_treasure_env)
    norm_treasure_env.reset(seed=0)
    _, rewards, _, _, _ = norm_treasure_env.step(1)  # down
    # Time rewards are not normalized (-1)
    np.testing.assert_almost_equal(rewards, [0.18, -1.0], decimal=2)
    rewards, _ = go_to_8_3(norm_treasure_env)
    np.testing.assert_almost_equal(rewards, [2.13, -1.0], decimal=2)


@pytest.mark.parametrize("gamma", [0.0, 0.9, 1.0])
@pytest.mark.parametrize("ending", ["terminal", "truncated", "manual"])
def test_normalization_episode_returns(gamma, ending):
    """Each episode contributes its full discounted prefixes, including its last step."""
    import gymnasium as gym

    env = mo_gym.make("deep-sea-treasure-v0")
    if ending == "truncated":
        env = gym.wrappers.TimeLimit(env, max_episode_steps=2)
    env = MONormalizeReward(env, idx=1, gamma=gamma)
    prefixes = []
    try:
        for episode in range(2):
            env.reset(seed=episode)
            np.testing.assert_array_equal(env.discounted_reward, [0.0])
            discounted = 0.0
            for action in [3, 1, 1] if ending == "terminal" else [3, 1]:
                _, reward, terminated, truncated, _ = env.step(action)
                discounted = gamma * discounted - 1
                prefixes.append(discounted)
                np.testing.assert_allclose(env.discounted_reward, [discounted])
                count = len(prefixes) + 1e-4
                mean = sum(prefixes) / count
                variance = (sum(value**2 for value in prefixes) + 1e-4) / count - mean**2
                np.testing.assert_allclose(env.return_rms.mean, mean)
                np.testing.assert_allclose(env.return_rms.var, variance)
                np.testing.assert_allclose(reward[1], -1 / np.sqrt(variance + env.epsilon))
                if terminated or truncated:
                    break
    finally:
        env.close()


def test_clip_wrapper():
    env = mo_gym.make("deep-sea-treasure-v0")
    clip_treasure_env = MOClipReward(env, idx=0, min_r=0, max_r=0.5)
    both_clipped_env = MOClipReward(clip_treasure_env, idx=1, min_r=-0.5, max_r=0)

    # Tests for both rewards clipped
    both_clipped_env.reset()
    _, rewards, _, _, _ = both_clipped_env.step(1)  # down
    np.testing.assert_allclose(rewards, [0.5, -0.5], rtol=0, atol=1e-2)
    rewards, _ = go_to_8_3(both_clipped_env)
    np.testing.assert_allclose(rewards, [0.5, -0.5], rtol=0, atol=1e-2)

    # Tests for only treasure clipped
    clip_treasure_env.reset()
    _, rewards, _, _, _ = clip_treasure_env.step(1)  # down
    # Time rewards are not clipped (-1)
    np.testing.assert_allclose(rewards, [0.5, -1.0], rtol=0, atol=1e-2)
    rewards, _ = go_to_8_3(clip_treasure_env)
    np.testing.assert_allclose(rewards, [0.5, -1.0], rtol=0, atol=1e-2)


@pytest.mark.parametrize("idx", [2, 7, -3, -9])
def test_reward_index_outside_the_reward_vector(idx):
    """An index that cannot address a reward component is rejected on construction.

    `deep-sea-treasure-v0` has two of them, so anything outside [-2, 1] used to be
    accepted and then raised `IndexError` from inside numpy several steps later.
    """
    with pytest.raises(ValueError, match="reward components"):
        MONormalizeReward(mo_gym.make("deep-sea-treasure-v0"), idx=idx)

    with pytest.raises(ValueError, match="reward components"):
        MOClipReward(mo_gym.make("deep-sea-treasure-v0"), idx=idx, min_r=0, max_r=1)


@pytest.mark.parametrize("idx", [0, 1, -1, -2])
def test_reward_index_inside_the_reward_vector(idx):
    """Every valid index keeps working, negative ones included."""
    env = MONormalizeReward(mo_gym.make("deep-sea-treasure-v0"), idx=idx)
    env.reset(seed=0)
    env.step(1)
    env.close()


@pytest.mark.parametrize("gamma", [-1.0, -0.01, 1.01, 2.0, 99])
def test_normalize_reward_rejects_gamma_outside_unit_interval(gamma):
    """The accumulator is multiplied by `gamma` every step, so it diverges outside [0, 1]."""
    with pytest.raises(ValueError, match="interval"):
        MONormalizeReward(mo_gym.make("deep-sea-treasure-v0"), idx=0, gamma=gamma)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.99, 1.0])
def test_normalize_reward_accepts_gamma_in_unit_interval(gamma):
    """Both endpoints are meaningful: 0 keeps only the immediate reward, 1 is undiscounted."""
    env = MONormalizeReward(mo_gym.make("deep-sea-treasure-v0"), idx=0, gamma=gamma)
    assert env.gamma == gamma
    env.close()


@pytest.mark.parametrize("epsilon", [0.0, -1e-8, -1.0])
def test_normalize_reward_rejects_non_positive_epsilon(epsilon):
    """`epsilon` sits under a square root to keep the division away from zero."""
    with pytest.raises(ValueError, match="strictly positive"):
        MONormalizeReward(mo_gym.make("deep-sea-treasure-v0"), idx=0, epsilon=epsilon)


def test_clip_reward_rejects_crossed_bounds():
    """`np.clip` with crossed bounds pins the component to `max_r` instead of clipping."""
    with pytest.raises(ValueError, match="greater than"):
        MOClipReward(mo_gym.make("deep-sea-treasure-v0"), idx=0, min_r=5.0, max_r=1.0)

    # Equal bounds are a legitimate way to pin a component and stay accepted.
    env = MOClipReward(mo_gym.make("deep-sea-treasure-v0"), idx=0, min_r=1.0, max_r=1.0)
    env.close()


def test_mo_record_ep_statistic():
    env = mo_gym.make("deep-sea-treasure-v0")
    env = MORecordEpisodeStatistics(env, gamma=0.97)

    env.reset()
    _, info = go_to_8_3(env)

    assert isinstance(info["episode"]["r"], np.ndarray)
    assert isinstance(info["episode"]["dr"], np.ndarray)
    assert info["episode"]["r"].shape == (2,)
    assert info["episode"]["dr"].shape == (2,)
    assert tuple(info["episode"]["r"]) == (np.float32(8.2), np.float32(-3.0))
    np.testing.assert_allclose(info["episode"]["dr"], [7.71538, -2.9109], rtol=0, atol=1e-2)
    # 0 * 0.97**0 + 0 * 0.97**1 + 8.2 * 0.97**2 == 7.71538
    # -1 * 0.97**0 + -1 * 0.97**1 + -1 * 0.97**2 == -2.9109
    assert isinstance(info["episode"]["l"], int)
    assert info["episode"]["l"] == 3
    assert isinstance(info["episode"]["t"], float)


def test_mo_record_ep_statistic_custom_stats_key():
    env = MORecordEpisodeStatistics(mo_gym.make("deep-sea-treasure-v0"), stats_key="custom")
    env.reset()
    _, info = go_to_8_3(env)

    assert "episode" not in info
    assert isinstance(info["custom"]["r"], np.ndarray)
    assert isinstance(info["custom"]["dr"], np.ndarray)
    assert info["custom"]["l"] == 3
    assert isinstance(info["custom"]["t"], float)


@pytest.mark.parametrize("skip", [2, 3, 4, 6])
@pytest.mark.parametrize("limit,action", [(100, 1), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (100, 3)])
def test_max_and_skip_uses_last_observations(skip, limit, action):
    """Early termination and truncation use frames from the current call and episode."""
    native = mo_gym.make("deep-sea-treasure-v0", max_episode_steps=limit)
    wrapped = MOMaxAndSkipObservation(mo_gym.make("deep-sea-treasure-v0", max_episode_steps=limit), skip=skip)
    try:
        for episode in range(2):
            native.reset(seed=episode)
            wrapped.reset(seed=episode)
            for _ in range(2):
                frames, expected_reward = [], np.zeros(2, dtype=np.float32)
                for _ in range(skip):
                    obs, reward, terminated, truncated, info = native.step(action)
                    frames.append(obs.copy())
                    expected_reward += reward
                    if terminated or truncated:
                        break
                actual, reward, actual_terminated, actual_truncated, actual_info = wrapped.step(action)
                np.testing.assert_array_equal(actual, np.maximum.reduce(frames[-2:]))
                np.testing.assert_array_equal(reward, expected_reward)
                assert (actual_terminated, actual_truncated) == (terminated, truncated)
                assert actual_info == info
                if terminated or truncated:
                    break
    finally:
        native.close()
        wrapped.close()


@pytest.mark.parametrize("gamma", [0.0, 0.97, 1.0, np.float32(0.97), np.array([0.97])])
@pytest.mark.parametrize("reward_dtype", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("reward_dim", [1, 4])
@pytest.mark.parametrize("terminated", [False, True])
def test_record_episode_statistics_preserves_discounted_array_arithmetic(gamma, reward_dtype, reward_dim, terminated):
    """Discounting keeps the original array promotion and episode boundaries."""
    rewards = np.random.default_rng(4).uniform(-5.0, 9.0, (5, reward_dim)).astype(reward_dtype)

    class FixedRewards(gym.Env):
        observation_space = gym.spaces.Discrete(1)
        action_space = gym.spaces.Discrete(1)
        reward_space = gym.spaces.Box(-10, 10, (reward_dim,), dtype=reward_dtype)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.index = 0
            return 0, {}

        def step(self, action):
            reward = rewards[self.index]
            self.index += 1
            done = self.index == len(rewards)
            return 0, reward, done and terminated, done and not terminated, {}

    with MORecordEpisodeStatistics(FixedRewards(), gamma=gamma, stats_key="custom") as env:
        for _ in range(2):
            env.reset()
            expected = np.zeros(reward_dim, dtype=np.float32)
            for step, reward in enumerate(rewards):
                _, returned_reward, end, timeout, info = env.step(0)
                expected += reward * np.repeat(gamma**step, reward_dim)
                np.testing.assert_array_equal(returned_reward, reward)
                assert env.disc_episode_returns.tobytes() == expected.tobytes()
                if end or timeout:
                    assert info["custom"]["dr"].tobytes() == expected.tobytes()
                    assert info["custom"]["l"] == len(rewards)
                    assert not np.shares_memory(info["custom"]["dr"], env.disc_episode_returns)
                else:
                    assert "custom" not in info
