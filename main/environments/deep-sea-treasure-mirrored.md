# Deep-Sea-Treasure-Mirrored

![image](_static/videos/deep-sea-treasure-mirrored.gif)

|                   |                                                      |
|-------------------|------------------------------------------------------|
| Action Space      | Discrete(4)                                          |
| Observation Shape | (2,)                                                 |
| Observation High  | [20 20]                                              |
| Observation Low   | [0 0]                                                |
| Reward Shape      | (2,)                                                 |
| Reward High       | [124.  -1.]                                          |
| Reward Low        | [ 0. -1.]                                            |
| Import            | `mo_gymnasium.make("deep-sea-treasure-mirrored-v0")` |

## Description

The Deep Sea Treasure environment is classic MORL problem in which the agent controls a submarine in a 2D grid world.

## Observation Space

The observation space is a 2D discrete box with values in [0, 10] for the x and y coordinates of the submarine.

## Action Space

The actions is a discrete space where:

- 0: up
- 1: down
- 2: left
- 3: right

## Reward Space

The reward is 2-dimensional:

- treasure value: the value of the treasure at the current position
- time penalty: -1 at each time step

## Starting State

The starting state is always the same: (0, 0)

## Episode Termination

The episode terminates when the agent reaches a treasure.

## Arguments

- dst_map: the map of the deep sea treasure. Default is the convex map from Yang et al. (2019). To change, use `mo_gymnasium.make("DeepSeaTreasure-v0", dst_map=CONCAVE_MAP | MIRRORED_MAP).`
- float_state: if True, the state is a 2D continuous box with values in [0.0, 0.1 \* (size - 1)] for the row and column coordinates of the submarine, i.e. [0.0, 1.0] on the 11x11 maps and up to 1.9 for the columns of the mirrored map.

## Credits

The code was adapted from: [Yang’s source](https://github.com/RunzheYang/MORL).
The background art is from https://ansimuz.itch.io/underwater-fantasy-pixel-art-environment.
The submarine art was created with the assistance of DALL·E 2.
