import inspect

import gymnasium as gym
import numpy as np
import pytest

import mo_gymnasium as mo_gym
from mo_gymnasium.wrappers.vector import (
    MOAsyncVectorEnv,
    MORecordEpisodeStatistics,
    MOSyncVectorEnv,
)


def _test_logic(envs, num_envs: int):
    obs, rewards, terminateds, truncateds, infos = envs.step(envs.action_space.sample())
    assert len(obs) == num_envs, "Number of observations do not match the number of envs"
    assert len(rewards) == num_envs, "Number of rewards do not match the number of envs"
    assert len(terminateds) == num_envs, "Number of terminateds do not match the number of envs"
    assert len(truncateds) == num_envs, "Number of truncateds do not match the number of envs"


def test_mo_sync_wrapper():
    num_envs = 3
    envs = MOSyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(num_envs)])

    envs.reset()
    _test_logic(envs, num_envs)
    envs.close()


def test_mo_async_wrapper():
    num_envs = 3
    envs = MOAsyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(num_envs)])
    envs.reset()
    _test_logic(envs, num_envs)
    envs.close()


def _test_autoreset_logic(envs):
    obs, infos = envs.reset()
    assert (obs[0] == [0, 0]).all()
    assert (obs[1] == [0, 0]).all()
    obs, rewards, terminateds, truncateds, infos = envs.step([0, 1])
    assert (obs[0] == [0, 0]).all()
    assert (obs[1] == [1, 0]).all()
    # Use np assert almost equal to avoid floating point errors
    np.testing.assert_almost_equal(rewards[0], np.array([0.0, -1.0], dtype=np.float32), decimal=2)
    np.testing.assert_almost_equal(rewards[1], np.array([0.7, -1.0], dtype=np.float32), decimal=2)
    assert not terminateds[0]
    assert terminateds[1]  # This one is done
    assert not truncateds[0]
    assert not truncateds[1]
    obs, rewards, terminateds, truncateds, infos = envs.step([0, 1])
    assert (obs[0] == [0, 0]).all()
    assert (obs[1] == [0, 0]).all()
    assert (rewards[0] == [0.0, -1.0]).all()
    assert (rewards[1] == [0.0, 0.0]).all()  # Reset step
    assert not terminateds[0]
    assert not terminateds[1]  # Not done anymore


def test_mo_sync_autoreset():
    num_envs = 2
    envs = MOSyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(num_envs)])

    _test_autoreset_logic(envs)
    envs.close()


def test_mo_async_autoreset():
    num_envs = 2
    envs = MOAsyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(num_envs)])

    _test_autoreset_logic(envs)
    envs.close()


def _test_record_ep_statistic_logic(envs, num_envs: int):
    envs.reset()
    terminateds = np.array([False] * num_envs)
    info = {}
    obs, rewards, terminateds, _, info = envs.step([0, 3])
    obs, rewards, terminateds, _, info = envs.step([0, 1])
    obs, rewards, terminateds, _, info = envs.step([0, 1])

    assert isinstance(info["episode"]["r"], np.ndarray)
    assert isinstance(info["episode"]["dr"], np.ndarray)
    # Episode records are vectorized because multiple environments
    assert info["episode"]["r"].shape == (num_envs, 2)
    np.testing.assert_almost_equal(info["episode"]["r"][0], np.array([0.0, 0.0], dtype=np.float32), decimal=2)
    np.testing.assert_almost_equal(info["episode"]["r"][1], np.array([8.2, -3.0], dtype=np.float32), decimal=2)
    assert info["episode"]["dr"].shape == (num_envs, 2)
    np.testing.assert_almost_equal(info["episode"]["dr"][0], np.array([0.0, 0.0], dtype=np.float32), decimal=2)
    np.testing.assert_almost_equal(info["episode"]["dr"][1], np.array([7.72, -2.91], dtype=np.float32), decimal=2)
    assert isinstance(info["episode"]["l"], np.ndarray)
    np.testing.assert_almost_equal(info["episode"]["l"], np.array([0, 3], dtype=np.float32), decimal=2)
    assert isinstance(info["episode"]["t"], np.ndarray)


def test_mo_record_ep_statistic_vector_env():
    num_envs = 2
    envs = MOSyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(num_envs)])
    envs = MORecordEpisodeStatistics(envs, gamma=0.97)
    _test_record_ep_statistic_logic(envs, num_envs)
    envs.close()


def test_mo_record_ep_statistic_vector_env_async():
    num_envs = 2
    envs = MOAsyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(num_envs)])
    envs = MORecordEpisodeStatistics(envs, gamma=0.97)
    _test_record_ep_statistic_logic(envs, num_envs)
    envs.close()


def test_mo_record_ep_statistic_disc_return_reset_between_episodes():
    # Regression: disc_episode_returns must be zeroed for autoreset sub-envs so a new
    # episode's discounted return is not polluted by the previous episode's.
    envs = MOSyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0")])
    envs = MORecordEpisodeStatistics(envs, gamma=0.97)
    envs.reset()
    # Episode 1: reach the (8.2, -3) treasure in 3 steps (same trajectory as go_to_8_3)
    envs.step([3])
    envs.step([1])
    _, _, terminateds, _, info = envs.step([1])
    assert terminateds[0]
    np.testing.assert_allclose(info["episode"]["dr"][0], [7.71538, -2.9109], rtol=0, atol=1e-2)
    # Autoreset step (reward is 0 for the reset sub-env)
    envs.step([0])
    # Episode 2: identical trajectory must yield the identical discounted return
    envs.step([3])
    envs.step([1])
    _, _, terminateds, _, info = envs.step([1])
    assert terminateds[0]
    np.testing.assert_allclose(info["episode"]["dr"][0], [7.71538, -2.9109], rtol=0, atol=1e-2)
    envs.close()


@pytest.mark.parametrize("shared_memory", [True, False])
@pytest.mark.parametrize("truncate", [True, False])
def test_mo_record_ep_statistics_same_step(shared_memory, truncate):
    envs = MORecordEpisodeStatistics(
        MOAsyncVectorEnv(
            [
                lambda: mo_gym.make("deep-sea-treasure-v0", max_episode_steps=1 if truncate else 100),
                lambda: mo_gym.make("deep-sea-treasure-v0", max_episode_steps=3 if truncate else 100),
            ],
            shared_memory=shared_memory,
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        ),
        gamma=0.5,
    )
    episode_rewards = [[], []]
    expected_returns, expected_lengths = [], []
    try:
        envs.reset(seed=0)
        for _ in range(3):
            for action in [3, 1, 1]:
                actions = [0, 0] if truncate else [1, action]
                _, rewards, terminated, truncated, info = envs.step(actions)
                dones = np.logical_or(terminated, truncated)
                np.testing.assert_array_equal(info["_episode"], dones)
                for i in range(2):
                    episode_rewards[i].append(rewards[i].copy())
                    if dones[i]:
                        trajectory = np.array(episode_rewards[i])
                        length = len(trajectory)
                        expected_return = trajectory.sum(axis=0)
                        expected_discounted_return = (trajectory * 0.5 ** np.arange(length)[:, None]).sum(axis=0)
                        np.testing.assert_allclose(info["episode"]["r"][i], expected_return)
                        np.testing.assert_allclose(info["episode"]["dr"][i], expected_discounted_return)
                        assert info["episode"]["l"][i] == length
                        expected_returns.append(expected_return)
                        expected_lengths.append(length)
                        episode_rewards[i].clear()
        np.testing.assert_allclose(envs.return_queue, expected_returns)
        np.testing.assert_array_equal(envs.length_queue, expected_lengths)
        assert envs.episode_count == 12
    finally:
        envs.close()


def _test_gym_wrapper_and_vector_logic(envs, num_envs: int):
    envs.reset()
    for i in range(30):
        obs, rewards, terminateds, truncateds, infos = envs.step(envs.action_space.sample())
    assert len(obs) == num_envs, "Number of observations do not match the number of envs"
    assert len(rewards) == num_envs, "Number of rewards do not match the number of envs"
    assert len(terminateds) == num_envs, "Number of terminateds do not match the number of envs"
    assert len(truncateds) == num_envs, "Number of truncateds do not match the number of envs"


def test_gym_wrapper_and_vector():
    # This tests the integration of gym-wrapped envs with MO-Gymnasium vectorized envs
    num_envs = 2
    envs = MOSyncVectorEnv(
        [lambda: gym.wrappers.NormalizeObservation(mo_gym.make("deep-sea-treasure-v0")) for _ in range(num_envs)]
    )
    _test_gym_wrapper_and_vector_logic(envs, num_envs)
    envs.close()


def test_gym_wrapper_and_vector_async():
    num_envs = 2
    envs = MOAsyncVectorEnv(
        [lambda: gym.wrappers.NormalizeObservation(mo_gym.make("deep-sea-treasure-v0")) for _ in range(num_envs)]
    )
    _test_gym_wrapper_and_vector_logic(envs, num_envs)
    envs.close()


@pytest.mark.parametrize("shared_memory", [True, False])
@pytest.mark.parametrize("max_concurrency", [None, 1, 2])
def test_mo_async_concurrency(shared_memory, max_concurrency):
    kwargs = {}
    if max_concurrency is not None:
        if "max_concurrency" not in inspect.signature(gym.vector.AsyncVectorEnv).parameters:
            pytest.skip("Gymnasium does not support max_concurrency")
        kwargs["max_concurrency"] = max_concurrency
    envs = MOAsyncVectorEnv(
        [lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(2)],
        shared_memory=shared_memory,
        **kwargs,
    )
    try:
        envs.reset(seed=0)
        _test_autoreset_logic(envs)
    finally:
        envs.close()


@pytest.mark.parametrize("shared_memory", [True, False])
@pytest.mark.parametrize("masked_reset", [True, False])
def test_mo_async_step_after_explicit_reset(shared_memory, masked_reset):
    envs = MOAsyncVectorEnv(
        [lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(2)],
        shared_memory=shared_memory,
    )
    try:
        envs.reset(seed=0)
        _, _, terminated, _, _ = envs.step([1, 3])
        np.testing.assert_array_equal(terminated, [True, False])
        if masked_reset:
            envs.reset(options={"reset_mask": np.array([True, False])})
        else:
            envs.reset()
        obs, rewards, terminated, truncated, _ = envs.step([3, 3])
        np.testing.assert_array_equal(obs, [[0, 1], [0, 2 if masked_reset else 1]])
        np.testing.assert_array_equal(rewards, [[0, -1], [0, -1]])
        assert not terminated.any() and not truncated.any()
    finally:
        envs.close()


@pytest.mark.parametrize("copy", [True, False])
def test_episode_mask_survives_partial_reset(copy):
    envs = MORecordEpisodeStatistics(
        MOSyncVectorEnv([lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(2)], copy=copy)
    )
    try:
        envs.reset(seed=42)
        _, rewards, terminated, truncated, info = envs.step([1, 3])
        np.testing.assert_array_equal(terminated, [True, False])
        np.testing.assert_array_equal(truncated, [False, False])
        np.testing.assert_array_equal(info["_episode"], [True, False])
        expected_rewards = rewards.copy()
        expected_returns = info["episode"]["r"].copy()
        expected_discounted_returns = info["episode"]["dr"].copy()

        envs.reset(options={"reset_mask": np.array([True, False])})

        np.testing.assert_array_equal(envs.prev_dones, [False, False])
        np.testing.assert_array_equal(info["_episode"], [True, False])
        np.testing.assert_array_equal(rewards, expected_rewards)
        np.testing.assert_array_equal(info["episode"]["r"], expected_returns)
        np.testing.assert_array_equal(info["episode"]["dr"], expected_discounted_returns)
    finally:
        envs.close()


@pytest.mark.parametrize("kind", ["sync", "async_shared", "async_serial"])
@pytest.mark.parametrize("retained", [0, 1])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_partial_reset_preserves_other_episode_statistics(kind, retained, gamma):
    """Resetting one game leaves the other game's reward, discount and length intact."""
    makers = [lambda: mo_gym.make("deep-sea-treasure-v0") for _ in range(2)]
    if kind == "sync":
        vec = MOSyncVectorEnv(makers)
    else:
        vec = MOAsyncVectorEnv(makers, shared_memory=kind == "async_shared")
    envs = MORecordEpisodeStatistics(vec, gamma=gamma)
    try:
        envs.reset(seed=0)
        envs.step([3, 3])
        start_time = envs.episode_start_times[retained]
        mask = np.array([i != retained for i in range(2)])
        envs.reset(options={"reset_mask": mask.copy()})
        np.testing.assert_array_equal(envs.episode_returns[retained], [0, -1])
        np.testing.assert_array_equal(envs.disc_episode_returns[retained], [0, -1])
        assert envs.episode_lengths[retained] == 1
        assert envs.episode_start_times[retained] == start_time
        envs.step([1, 1])
        envs.reset(options={"reset_mask": mask.copy()})
        _, _, terminated, _, info = envs.step([1, 1])
        assert terminated[retained]
        np.testing.assert_allclose(info["episode"]["r"][retained], [8.2, -3])
        np.testing.assert_allclose(info["episode"]["dr"][retained], [8.2 * gamma**2, -(1 + gamma + gamma**2)])
        assert info["episode"]["l"][retained] == 3
        envs.reset()
        np.testing.assert_array_equal(envs.episode_returns, np.zeros((2, 2)))
        np.testing.assert_array_equal(envs.disc_episode_returns, np.zeros((2, 2)))
        np.testing.assert_array_equal(envs.episode_lengths, [0, 0])
        np.testing.assert_array_equal(envs.prev_dones, [False, False])
    finally:
        envs.close()
