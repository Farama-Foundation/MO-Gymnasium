# MO-Highway-Fast

![image](_static/videos/mo-highway-fast.gif)

|                   |                                                                                                                                              |
|-------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | Discrete(5)                                                                                                                                  |
| Observation Shape | (5, 5)                                                                                                                                       |
| Observation High  | [[inf inf inf inf inf]  [inf inf inf inf inf]  [inf inf inf inf inf]  [inf inf inf inf inf]  [inf inf inf inf inf]]                          |
| Observation Low   | [[-inf -inf -inf -inf -inf]  [-inf -inf -inf -inf -inf]  [-inf -inf -inf -inf -inf]  [-inf -inf -inf -inf -inf]  [-inf -inf -inf -inf -inf]] |
| Reward Shape      | (3,)                                                                                                                                         |
| Reward High       | [1. 1. 0.]                                                                                                                                   |
| Reward Low        | [ 0.  0. -1.]                                                                                                                                |
| Import            | `mo_gymnasium.make("mo-highway-fast-v0")`                                                                                                    |

A multi-objective version of the HighwayFastEnv environment.
