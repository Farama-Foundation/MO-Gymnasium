# Release Notes

## MO-Gymnasium 1.3.3 Release: New pixel art, drop Python 3.10, bug fixes, and more

*Released on 2026-11-25 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v1.3.3) - [PyPI](https://pypi.org/project/mo-gymnasium/1.3.3/)*

### What’s Changed

* Python 3.10 on Build Docs workflow by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/124](https://github.com/Farama-Foundation/MO-Gymnasium/pull/124)
* Avoid full pygame.init() when rendering for faster startup by @RewardGuard in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/137](https://github.com/Farama-Foundation/MO-Gymnasium/pull/137)
* Switch to pygame-ce, remove redundant dependency defintions by @jkterry1 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/136](https://github.com/Farama-Foundation/MO-Gymnasium/pull/136)
* Docs: show a screenshot for envs without rgb_array rendering (fixes missing fishwood figure) by @BolunDai0216 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/139](https://github.com/Farama-Foundation/MO-Gymnasium/pull/139)
* Python 3.14 support by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/128](https://github.com/Farama-Foundation/MO-Gymnasium/pull/128)
* Fix tests badge showing failing while main is passing by @philipmk42 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/141](https://github.com/Farama-Foundation/MO-Gymnasium/pull/141)
* chore(docs): update to use celshast by @Trenza1ore in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/143](https://github.com/Farama-Foundation/MO-Gymnasium/pull/143)
* Potential fix for code scanning alert no. 2: Workflow does not contain permissions by @jkterry1 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/146](https://github.com/Farama-Foundation/MO-Gymnasium/pull/146)
* Potential fix for code scanning alert no. 3: Workflow does not contain permissions by @jkterry1 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/145](https://github.com/Farama-Foundation/MO-Gymnasium/pull/145)
* Bump actions/setup-python from 2 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/149](https://github.com/Farama-Foundation/MO-Gymnasium/pull/149)
* Bump actions/download-artifact from 4 to 8 by @dependabot[bot] in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/150](https://github.com/Farama-Foundation/MO-Gymnasium/pull/150)
* Bump actions/upload-artifact from 4 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/147](https://github.com/Farama-Foundation/MO-Gymnasium/pull/147)
* Bump actions/checkout from 2 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/148](https://github.com/Farama-Foundation/MO-Gymnasium/pull/148)
* Reset discounted episode returns between episodes in vectorized MORecordEpisodeStatistics by @teddytennant in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/142](https://github.com/Farama-Foundation/MO-Gymnasium/pull/142)
* Fix order of objectives in DST reward space documentation by @AsadJeewa in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/153](https://github.com/Farama-Foundation/MO-Gymnasium/pull/153)
* Validate the arguments of MONormalizeReward and MOClipReward by @DenisDrobyshev in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/151](https://github.com/Farama-Foundation/MO-Gymnasium/pull/151)
* Include the goal-step time penalty in MountainCar reward_space by @teddytennant in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/155](https://github.com/Farama-Foundation/MO-Gymnasium/pull/155)
* Fix misspelled incremental_frame_skip on Minecart by @teddytennant in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/156](https://github.com/Farama-Foundation/MO-Gymnasium/pull/156)
* Drop Python 3.10 support by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/162](https://github.com/Farama-Foundation/MO-Gymnasium/pull/162)
* Fix CI failures from shared reward weights and Minecart pixels by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/163](https://github.com/Farama-Foundation/MO-Gymnasium/pull/163)
* Support the Gymnasium async worker semaphore by @antonsoo in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/164](https://github.com/Farama-Foundation/MO-Gymnasium/pull/164)
* Clear pending autoreset after an explicit async reset by @antonsoo in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/165](https://github.com/Farama-Foundation/MO-Gymnasium/pull/165)
* Fix MORecordEpisodeStatistics ignoring a custom stats_key by @mottopanikeiku in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/166](https://github.com/Farama-Foundation/MO-Gymnasium/pull/166)
* Count every transition in MORecordEpisodeStatistics with same-step autoreset by @mottopanikeiku in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/168](https://github.com/Farama-Foundation/MO-Gymnasium/pull/168)
* Preserve vector episode statistics during masked reset by @antonsoo in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/170](https://github.com/Farama-Foundation/MO-Gymnasium/pull/170)
* Keep reward normalization within each episode by @antonsoo in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/171](https://github.com/Farama-Foundation/MO-Gymnasium/pull/171)
* Bump pyupgrade to v3.22.0 to fix pre-commit on Python 3.14 by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/174](https://github.com/Farama-Foundation/MO-Gymnasium/pull/174)
* Use SVG favicon so it stays sharp on high-DPI screens by @BolunDai0216 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/176](https://github.com/Farama-Foundation/MO-Gymnasium/pull/176)
* Fix homepage logo visibility in dark mode by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/177](https://github.com/Farama-Foundation/MO-Gymnasium/pull/177)
* Discount the resource-gathering Pareto front from the first step by @Sonica-B in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/175](https://github.com/Farama-Foundation/MO-Gymnasium/pull/175)
* Fix observations when frame skipping ends early by @antonsoo in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/169](https://github.com/Farama-Foundation/MO-Gymnasium/pull/169)
* Complete Four Room pixel art update and fix CI (#161) by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/167](https://github.com/Farama-Foundation/MO-Gymnasium/pull/167)
* Use new pixel art for Fruit Tree (#158) by @rahulkhandur in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/160](https://github.com/Farama-Foundation/MO-Gymnasium/pull/160)

### New Contributors

* @RewardGuard made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/137](https://github.com/Farama-Foundation/MO-Gymnasium/pull/137)
* @jkterry1 made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/136](https://github.com/Farama-Foundation/MO-Gymnasium/pull/136)
* @BolunDai0216 made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/139](https://github.com/Farama-Foundation/MO-Gymnasium/pull/139)
* @philipmk42 made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/141](https://github.com/Farama-Foundation/MO-Gymnasium/pull/141)
* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/143](https://github.com/Farama-Foundation/MO-Gymnasium/pull/143)
* @dependabot[bot] made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/149](https://github.com/Farama-Foundation/MO-Gymnasium/pull/149)
* @teddytennant made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/142](https://github.com/Farama-Foundation/MO-Gymnasium/pull/142)
* @AsadJeewa made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/153](https://github.com/Farama-Foundation/MO-Gymnasium/pull/153)
* @DenisDrobyshev made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/151](https://github.com/Farama-Foundation/MO-Gymnasium/pull/151)
* @jyotirmaypaliwal made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/162](https://github.com/Farama-Foundation/MO-Gymnasium/pull/162)
* @antonsoo made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/164](https://github.com/Farama-Foundation/MO-Gymnasium/pull/164)
* @mottopanikeiku made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/166](https://github.com/Farama-Foundation/MO-Gymnasium/pull/166)
* @Sonica-B made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/175](https://github.com/Farama-Foundation/MO-Gymnasium/pull/175)
* @rahulkhandur made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/160](https://github.com/Farama-Foundation/MO-Gymnasium/pull/160)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v-1.3.2…v1.3.3](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v-1.3.2...v1.3.3)

## -1.3.2: MO-Gymnasium 1.3.2 Release: Numpy 2.0, MOAyncVectorEnv, and more

*Released on 2026-02-11 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v-1.3.2) - [PyPI](https://pypi.org/project/mo-gymnasium/-1.3.2/)*

### What’s Changed

* Deep sea treasure We have found that there is an error in the \_is_valid_state of the environment. by @Daiki04 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/112](https://github.com/Farama-Foundation/MO-Gymnasium/pull/112)
* Bugfix Four Room rendering by @Johnathan-L-Gross in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/113](https://github.com/Farama-Foundation/MO-Gymnasium/pull/113)
* Remove python 3.8 by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/118](https://github.com/Farama-Foundation/MO-Gymnasium/pull/118)
* Update pre-commit hooks by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/117](https://github.com/Farama-Foundation/MO-Gymnasium/pull/117)
* Add MOAsyncVectorEnv wrapper by @JaydenTeoh in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/115](https://github.com/Farama-Foundation/MO-Gymnasium/pull/115)
* Support Numpy 2.0 and Bump Python Version by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/120](https://github.com/Farama-Foundation/MO-Gymnasium/pull/120)
* Change Python version in build-docs-dev.yml by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/121](https://github.com/Farama-Foundation/MO-Gymnasium/pull/121)

### New Contributors

* @Daiki04 made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/112](https://github.com/Farama-Foundation/MO-Gymnasium/pull/112)
* @Johnathan-L-Gross made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/113](https://github.com/Farama-Foundation/MO-Gymnasium/pull/113)
* @JaydenTeoh made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/115](https://github.com/Farama-Foundation/MO-Gymnasium/pull/115)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.3.1…v-1.3.2](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.3.1...v-1.3.2)

## MO-Gymnasium 1.3.1 Release: Doc fixes

*Released on 2024-10-28 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v1.3.1) - [PyPI](https://pypi.org/project/mo-gymnasium/1.3.1/)*

Doc fixes

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.3.0…v1.3.1](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.3.0...v1.3.1)

## MO-Gymnasium 1.3.0 Release: New Mujoco v5 Environments

*Released on 2024-10-28 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v1.3.0) - [PyPI](https://pypi.org/project/mo-gymnasium/1.3.0/)*

This release adds the new Mujoco v5 environments:

- mo-ant-v5
- mo-ant-2obj-v5
- mo-hopper-v5
- mo-hopper-2obj-v5
- mo-walker2d-v5
- mo-halfcheetah-v5
- mo-humanoid-v5
- mo-swimmer-v5

### What’s Changed

* Add Mujoco v5 environments by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/85](https://github.com/Farama-Foundation/MO-Gymnasium/pull/85)
* Add Python 3.12 support by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/108](https://github.com/Farama-Foundation/MO-Gymnasium/pull/108)
* Remove pymoo dep by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/109](https://github.com/Farama-Foundation/MO-Gymnasium/pull/109)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.2.0…v1.3.0](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.2.0...v1.3.0)

## MO-Gymnasium 1.2.0 Release: Update Gymnasium to v1.0.0, New Mountaincar Environments, Documentation and Test Improvements, and more

*Released on 2024-10-16 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v1.2.0) - [PyPI](https://pypi.org/project/mo-gymnasium/1.2.0/)*

### Breaking Changes

* Similar to Gymnasium v1.0, `VecEnv`s now differ from normal `Env`s. The associated wrappers also differ. See [Gymnasium 1.0.0 release notes](https://gymnasium.farama.org/gymnasium_release_notes/#release-v1-0-0).
* Wrappers have been moved to their `wrappers` subpackage, e.g., `from mo_gymnasium import MORecordEpisodeStatistics` -> `from mo_gymnasium.wrappers import MORecordEpisodeStatistics`. Vector wrappers can be found under `mo-gymnasium.wrappers.vector`. See the [`tests/`](https://github.com/Farama-Foundation/MO-Gymnasium/tree/main/tests) folder or our [documentation](https://mo-gymnasium.farama.org/main/wrappers/vector_wrappers/) for example usage.

### Environments

* Update Gymnasium to v1.0.0 by @LucasAlegre & @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/95](https://github.com/Farama-Foundation/MO-Gymnasium/pull/95)
* Add Gymnasium performance improvement to Lunar Lander by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/89](https://github.com/Farama-Foundation/MO-Gymnasium/pull/89)
* Update Lunar lander step to match performance with Gymnasium by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/91](https://github.com/Farama-Foundation/MO-Gymnasium/pull/91)
* Adding three different mo-mountain-car environments by @pranavg23 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/97](https://github.com/Farama-Foundation/MO-Gymnasium/pull/97)
* `Lunar-Lander` is now v3 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/95](https://github.com/Farama-Foundation/MO-Gymnasium/pull/95)

### Documentation and Tests

* Add pydoc on how to map the multi-objective reward to the original gymnasium reward by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/92](https://github.com/Farama-Foundation/MO-Gymnasium/pull/92)
* Documentation of new Mountain Car environments by @pranavg23 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/101](https://github.com/Farama-Foundation/MO-Gymnasium/pull/101)
* Add test that Gymnasium and MO-Gymnasium envs match by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/90](https://github.com/Farama-Foundation/MO-Gymnasium/pull/90)
* Add forgotten envs to doc by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/94](https://github.com/Farama-Foundation/MO-Gymnasium/pull/94)
* Add py.typed to allow mypy type checking by @sebimarkgraf in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/107](https://github.com/Farama-Foundation/MO-Gymnasium/pull/107)

### Bug Fixes

* breakable-bottles observation space correction by @scott-j-johnson in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/93](https://github.com/Farama-Foundation/MO-Gymnasium/pull/93)
* Fix fishwood’s inconsistent observation dimension by @timondesch in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/103](https://github.com/Farama-Foundation/MO-Gymnasium/pull/103)
* Fix Docs Generation by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/106](https://github.com/Farama-Foundation/MO-Gymnasium/pull/106)
* * (Issue #99) Fix disc_episode_returns off-by-one error by @Katze2664 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/100](https://github.com/Farama-Foundation/MO-Gymnasium/pull/100)
* Bump deprecated action by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/105](https://github.com/Farama-Foundation/MO-Gymnasium/pull/105)

### New Contributors

* @scott-j-johnson made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/93](https://github.com/Farama-Foundation/MO-Gymnasium/pull/93)
* @pranavg23 made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/97](https://github.com/Farama-Foundation/MO-Gymnasium/pull/97)
* @Katze2664 made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/100](https://github.com/Farama-Foundation/MO-Gymnasium/pull/100)
* @timondesch made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/103](https://github.com/Farama-Foundation/MO-Gymnasium/pull/103)
* @sebimarkgraf made their first contribution in #107

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.1.0…v1.2.0](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.1.0...v1.2.0)

## MO-Gymnasium 1.1.0 Release: New MuJoCo environments, Mirrored Deep Sea Treasure, Fruit Tree rendering, and more

*Released on 2024-03-11 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v1.1.0) - [PyPI](https://pypi.org/project/mo-gymnasium/1.1.0/)*

### Environments

* Add new MuJoCo environments by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/87](https://github.com/Farama-Foundation/MO-Gymnasium/pull/87)
* Add mirror DST env by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/79](https://github.com/Farama-Foundation/MO-Gymnasium/pull/79)

### Other improvements and utils

* Use .unwrapped to access reward_space by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/77](https://github.com/Farama-Foundation/MO-Gymnasium/pull/77)
* Add rendering for fruit_tree env by @tomekster in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/81](https://github.com/Farama-Foundation/MO-Gymnasium/pull/81)

### Documentation

* Group environments by type in docs by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/83](https://github.com/Farama-Foundation/MO-Gymnasium/pull/83)
* Add mirrored DST to docs by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/80](https://github.com/Farama-Foundation/MO-Gymnasium/pull/80)
* Update citations by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/86](https://github.com/Farama-Foundation/MO-Gymnasium/pull/86)

### Bug fixes

* unpin mujoco by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/84](https://github.com/Farama-Foundation/MO-Gymnasium/pull/84)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.0.1…v1.1.0](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.0.1...v1.1.0)

## MO-Gymnasium 1.0.1 Release: Support Gymnasium 0.29, breakable-bottles pygame render, and more

*Released on 2023-08-24 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v1.0.1) - [PyPI](https://pypi.org/project/mo-gymnasium/1.0.1/)*

### Environments

* Add pygame render to breakable-bottles by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/75](https://github.com/Farama-Foundation/MO-Gymnasium/pull/75)

### Wrapper

* Add MOMaxAndSkipObservation Wrapper by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/76](https://github.com/Farama-Foundation/MO-Gymnasium/pull/76)

### Other improvements and utils

* Modify LinearReward to return reward weights as part of info_dict by @ianleongudri in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/69](https://github.com/Farama-Foundation/MO-Gymnasium/pull/69)
* Add warning for order of wrapping in the MORecordEpisodeStatistics Wrapper by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/70](https://github.com/Farama-Foundation/MO-Gymnasium/pull/70)
* Support Gymnasium 0.29 by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/73](https://github.com/Farama-Foundation/MO-Gymnasium/pull/73)

### Documentation

* Add tuto for custom env creation by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/72](https://github.com/Farama-Foundation/MO-Gymnasium/pull/72)

### Bug fixes

* Fix test worker by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/67](https://github.com/Farama-Foundation/MO-Gymnasium/pull/67)
* Fix PF and CCS computation of minecart-deterministic-v0 by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/74](https://github.com/Farama-Foundation/MO-Gymnasium/pull/74)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.0.0…v1.0.1](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v1.0.0...v1.0.1)

## 1.0.0: MO-Gymnasium becomes mature

*Released on 2023-06-12 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v1.0.0) - [PyPI](https://pypi.org/project/mo-gymnasium/1.0.0/)*

### MO-Gymnasium 1.0.0 Release Notes

We are thrilled to introduce the mature release of [MO-Gymnasium](https://mo-gymnasium.farama.org/), a standardized API and collection of environments designed for Multi-Objective Reinforcement Learning (MORL).

MORL expands the capabilities of RL to scenarios where agents need to optimize multiple objectives, which may potentially conflict with each other. Each objective is represented by a distinct reward function. In this context, the agent learns to make trade-offs between these objectives based on a reward vector received after each step. For instance, in the well-known Mujoco halfcheetah environment, reward components are combined linearly using predefined weights as shown in the following code snippet from [Gymnasium](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/mujoco/half_cheetah_v4.py#LL201C9-L206C44):

```default
ctrl_cost = self.control_cost(action)
forward_reward = self._forward_reward_weight * x_velocity
reward = forward_reward - ctrl_cost
```

With MORL, users have the flexibility to determine the compromises they desire based on their preferences for each objective. Consequently, the environments in MO-Gymnasium do not have predefined weights. Thus, MO-Gymnasium extends the capabilities of [Gymnasium](https://gymnasium.farama.org/) to the multi-objective setting, where the agents receives a vectorial reward.

For example, here is an illustration of the multiple policies learned by an MORL agent for the `mo-halfcheetah` domain, balancing between saving battery and speed:

<img src="https://github.com/Farama-Foundation/MO-Gymnasium/assets/11799929/10796cae-6f84-4690-8e17-d23f792c32c2" width=400 /> 

This release marks the first mature version of MO-Gymnasium within Farama, indicating that the API is stable, and we have achieved a high level of quality in this library.

#### API

```default
import gymnasium as gym
import mo_gymnasium as mo_gym
import numpy as np

# It follows the original Gymnasium API ...
env = mo_gym.make('minecart-v0')

obs, info = env.reset()
# but vector_reward is a numpy array!
next_obs, vector_reward, terminated, truncated, info = env.step(your_agent.act(obs))

# Optionally, you can scalarize the reward function with the LinearReward wrapper.
# This allows to fall back to single objective RL
env = mo_gym.LinearReward(env, weight=np.array([0.8, 0.2, 0.2]))
```

#### Environments

We support environments ranging from MORL literature to inherently multi-objective problems in the RL literature such as Mujoco. An exhaustive list of environments is available on our [documentation website](https://mo-gymnasium.farama.org/environments/all-environments/).

#### Wrappers

Additionally, we provide a set of wrappers tailor made for MORL, such as `MONormalizeReward` which normalizes an element of the reward vector, or `LinearWrapper` which transforms the MOMDP into an MDP. See also our [documentation](https://mo-gymnasium.farama.org/wrappers/wrappers/).

#### New features and improvements

* Bump `highway-env` version in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/50](https://github.com/Farama-Foundation/MO-Gymnasium/pull/50)
* Add `mo-lunar-lander-continuous-v2` and `mo-hopper-2d-v4` environments in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/51](https://github.com/Farama-Foundation/MO-Gymnasium/pull/51)
* Add normalized action option to `water-reservoir-v0` in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/52](https://github.com/Farama-Foundation/MO-Gymnasium/pull/52)
* Accept zero-dimension numpy array as discrete action in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/55](https://github.com/Farama-Foundation/MO-Gymnasium/pull/55)
* Update pre-commit versions and fix small spelling mistake in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/56](https://github.com/Farama-Foundation/MO-Gymnasium/pull/56)
* Add method to compute known Pareto Front of fruit tree in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/57](https://github.com/Farama-Foundation/MO-Gymnasium/pull/57)
* Improve reward bounds on: Mario, minecart, mountain car, resource gathering, reacher in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/59](https://github.com/Farama-Foundation/MO-Gymnasium/pull/59), [https://github.com/Farama-Foundation/MO-Gymnasium/pull/60](https://github.com/Farama-Foundation/MO-Gymnasium/pull/60), [https://github.com/Farama-Foundation/MO-Gymnasium/pull/61](https://github.com/Farama-Foundation/MO-Gymnasium/pull/61)
* Add Python 3.11 support, drop Python 3.7 in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/65](https://github.com/Farama-Foundation/MO-Gymnasium/pull/65)

#### Bug fixes and documentation updates

* Fix water-reservoir bug caused by numpy randint deprecation in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/53](https://github.com/Farama-Foundation/MO-Gymnasium/pull/53)
* Fix missing edit button in website in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/58](https://github.com/Farama-Foundation/MO-Gymnasium/pull/58)
* Fix reward space and add reward bound tests in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/62](https://github.com/Farama-Foundation/MO-Gymnasium/pull/62)
* Add MO-Gymnasium logo to docs in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/64](https://github.com/Farama-Foundation/MO-Gymnasium/pull/64)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v0.3.4…v1.0.0](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v0.3.4...v1.0.0)

## MO-Gymnasium 0.3.4 Release: Known Pareto Front, improved renders and documentation

*Released on 2023-03-14 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v0.3.4) - [PyPI](https://pypi.org/project/mo-gymnasium/0.3.4/)*

### Changelogs

#### Environments

* Add new pixel art rendering for `deep-sea-treasure-v0`, `resource-gathering-v0` and `water-reservoir-v0` by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/41](https://github.com/Farama-Foundation/MO-Gymnasium/pull/41)
* Add `pareto_front` function to get known optimal front in DST, Minecart and Resource Gathering by @LucasAlegre and @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/45](https://github.com/Farama-Foundation/MO-Gymnasium/pull/45), [https://github.com/Farama-Foundation/MO-Gymnasium/pull/43](https://github.com/Farama-Foundation/MO-Gymnasium/pull/43);
* Add `deep-sea-treasure-concave-v0` by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/43](https://github.com/Farama-Foundation/MO-Gymnasium/pull/43)

#### Utils

* Moved evaluation utils to [MORL-Baselines](https://github.com/LucasAlegre/morl-baselines) by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/47](https://github.com/Farama-Foundation/MO-Gymnasium/pull/47)

#### Documentation

* Improve documentation and README by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/40](https://github.com/Farama-Foundation/MO-Gymnasium/pull/40)
* Create docs/README.md to link to a new CONTRIBUTING.md for docs by @mgoulao in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/42](https://github.com/Farama-Foundation/MO-Gymnasium/pull/42)
* Enable documentation versioning and release notes in website by @mgoulao in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/46](https://github.com/Farama-Foundation/MO-Gymnasium/pull/46)

### New Contributors

* @mgoulao made their first contribution in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/42](https://github.com/Farama-Foundation/MO-Gymnasium/pull/42)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/v0.3.3…0.3.4](https://github.com/Farama-Foundation/MO-Gymnasium/compare/v0.3.3...0.3.4)

## MO-Gymnasium 0.3.3 Release: Policy Evaluation bug fix, better documentation page

*Released on 2023-02-13 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/v0.3.3) - [PyPI](https://pypi.org/project/mo-gymnasium/0.3.3/)*

### New improvements/features

* Add EzPickle to all envs by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/34](https://github.com/Farama-Foundation/MO-Gymnasium/pull/34)
* Automatic generation of tests by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/37](https://github.com/Farama-Foundation/MO-Gymnasium/pull/37)

### Bugs fixed

* Fix highway env observation conversion by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/33](https://github.com/Farama-Foundation/MO-Gymnasium/pull/33)
* Fix bug in eval_mo which was passing None to all weight vectors
* Fix minecart and water-reservoir ObservationSpace dtype and bounds

### Documentation

* Improve documentation and readme by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/35](https://github.com/Farama-Foundation/MO-Gymnasium/pull/35)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.3.2…v0.3.3](https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.3.2...v0.3.3)

## MO-Gymnasium 0.3.2 Release: Bug fixes, improved webpage

*Released on 2023-02-03 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/0.3.2) - [PyPI](https://pypi.org/project/mo-gymnasium/0.3.2/)*

### Bug fixes

* Bump highway-env version, to fix rendering
* Add assets to the pypi release package

### Documentation

* Add gifs to the webpage

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.3.1…0.3.2](https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.3.1...0.3.2)

## MO-Gymnasium 0.3.1 Release: Improved documentation and MuJoco MO-Reacher environment

*Released on 2023-02-02 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/0.3.1) - [PyPI](https://pypi.org/project/mo-gymnasium/0.3.1/)*

This minor release adds “mo-reacher-v4”, a MuJoco version of the Reacher environment, fixes a bug in Lunar Lander and improves the library documentation.

### Environments

* Add mo-reacher-v4 by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/25](https://github.com/Farama-Foundation/MO-Gymnasium/pull/25)

### Documentation

* Use readme info directly in website by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/26](https://github.com/Farama-Foundation/MO-Gymnasium/pull/26)
* Add pydoc to all environments by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/31](https://github.com/Farama-Foundation/MO-Gymnasium/pull/31)

### Bug Fixes

* Hotfix lunar lander by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/27](https://github.com/Farama-Foundation/MO-Gymnasium/pull/27)
* MORecordEpisodeStatistics return scalars when not VecEnv by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/30](https://github.com/Farama-Foundation/MO-Gymnasium/pull/30)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.3.0…0.3.1](https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.3.0...0.3.1)

## MO-Gymnasium 0.3.0 Release: Migrate to Gymnasium

*Released on 2023-01-23 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/0.3.0) - [PyPI](https://pypi.org/project/mo-gymnasium/0.3.0/)*

This release marks our first release as part of the [Farama Foundation](https://farama.org/). Benefitting the Farama structure,  this library should reach a higher level of quality and more integration with the tools from the RL community.

### Breaking changes

* The package has been renamed MO-Gymnasium (it was previously called MO-Gym). We now also rely on Gymnasium instead of Gym, see the by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/16](https://github.com/Farama-Foundation/MO-Gymnasium/pull/16)
* Environments are now under the `envs` package, was previously accessible from root e.g.`mo_gymnasium.deep_sea_treasure` -> `mo_gymnasium.envs.deep_sea_treasure`.

### Environments

* Add mo-lunar-lander-v2 by @LucasAlegre in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/18](https://github.com/Farama-Foundation/MO-Gymnasium/pull/18)

### Quality of life

* CI setup  by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/19](https://github.com/Farama-Foundation/MO-Gymnasium/pull/19)
* Init documentation website by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/20](https://github.com/Farama-Foundation/MO-Gymnasium/pull/20)

### Community

* Add Farama Code Of Conduct by @ffelten in [https://github.com/Farama-Foundation/MO-Gymnasium/pull/21](https://github.com/Farama-Foundation/MO-Gymnasium/pull/21)

**Full Changelog**: [https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.2.1…0.3.0](https://github.com/Farama-Foundation/MO-Gymnasium/compare/0.2.1...0.3.0)

## 0.2.1

*Released on 2022-12-09 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/0.2.1) - [PyPI](https://pypi.org/project/mo-gymnasium/0.2.1/)*

* 5 new environments: `fishwood-v0` (ESR), `mo-MountainCarContinuous-v0`, `water-reservoir-v0`, `mo-highway-v0` and `mo-highway-fast-v0`;
* Revamped README file;
* Linting and automatic imports optimization;
* Updated bib file and citation;
* Few bugfixes.

## 0.2.0

*Released on 2022-09-25 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/0.2.0) - [PyPI](https://pypi.org/project/mo-gymnasium/0.2.0/)*

Support for new Gym>=0.26 API

## 0.1.2

*Released on 2022-09-25 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/0.1.2) - [PyPI](https://pypi.org/project/mo-gymnasium/0.1.2/)*

## 0.1.1

*Released on 2022-08-24 - [GitHub](https://github.com/Farama-Foundation/MO-Gymnasium/releases/tag/0.1.1) - [PyPI](https://pypi.org/project/mo-gymnasium/0.1.1/)*
