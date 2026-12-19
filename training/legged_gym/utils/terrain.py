# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import numpy as np
from numpy.random import choice
from scipy import interpolate

from isaacgym import terrain_utils
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg

class Terrain:
    def __init__(self, cfg: LeggedRobotCfg.terrain, num_robots) -> None:

        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type
        if self.type in ["none", 'plane']:
            return
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.proportions = [np.sum(cfg.terrain_proportions[:i+1]) for i in range(len(cfg.terrain_proportions))]

        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))

        # Per-tile procedural stair metadata.  The physics terrain remains the
        # same height field; these arrays let opt-in tasks place robots on a
        # known tread and evaluate foot motion relative to the exact risers
        # without changing any legacy terrain task.
        metadata_shape = (cfg.num_rows, cfg.num_cols)
        self.stair_mask = np.zeros(metadata_shape, dtype=np.bool_)
        self.stair_step_width = np.zeros(metadata_shape, dtype=np.float32)
        self.stair_step_height = np.zeros(metadata_shape, dtype=np.float32)
        self.stair_platform_half_extent = np.zeros(
            metadata_shape, dtype=np.float32
        )
        self.stair_num_steps = np.zeros(metadata_shape, dtype=np.int32)
        # Training-only terrain metadata.
        # 0 flat, 1 smooth slope, 2 rough slope, 3 stair ascent,
        # 4 stair descent, 5 discrete, 6 stepping stones, 7 gap, 8 pit.
        self.terrain_category = np.full(metadata_shape, -1, dtype=np.int8)

        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)

        self.border = int(cfg.border_size/self.cfg.horizontal_scale)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows , self.tot_cols), dtype=np.int16)
        if cfg.curriculum:
            self.curiculum()
        elif cfg.selected:
            self.selected_terrain()
        else:
            self.randomized_terrain()

        self.heightsamples = self.height_field_raw
        if self.type=="trimesh":
            self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(   self.height_field_raw,
                                                                                            self.cfg.horizontal_scale,
                                                                                            self.cfg.vertical_scale,
                                                                                            self.cfg.slope_treshold)

    def randomized_terrain(self):
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            choice = np.random.uniform(0, 1)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            terrain = self.make_terrain(choice, difficulty)
            self.add_terrain_to_map(terrain, i, j)

    def curiculum(self):
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                difficulty = i / self.cfg.num_rows
                choice = j / self.cfg.num_cols + 0.001

                terrain = self.make_terrain(choice, difficulty)
                self.add_terrain_to_map(terrain, i, j)

    def selected_terrain(self):
        terrain_type = self.cfg.terrain_kwargs.pop('type')
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            terrain = terrain_utils.SubTerrain("terrain",
                              width=self.width_per_env_pixels,
                              length=self.width_per_env_pixels,
                              vertical_scale=self.vertical_scale,
                              horizontal_scale=self.horizontal_scale)

            eval(terrain_type)(terrain, **self.cfg.terrain_kwargs.terrain_kwargs)
            self.add_terrain_to_map(terrain, i, j)

    def make_terrain(self, choice, difficulty):
        terrain = terrain_utils.SubTerrain(   "terrain",
                                width=self.width_per_env_pixels,
                                length=self.width_per_env_pixels,
                                vertical_scale=self.cfg.vertical_scale,
                                horizontal_scale=self.cfg.horizontal_scale)
        terrain.category_id = -1
        slope = difficulty * 0.4
        slope_curriculum_degrees = getattr(
            self.cfg, "slope_curriculum_degrees", None
        )
        if slope_curriculum_degrees is not None:
            if not slope_curriculum_degrees or any(
                float(value) < 0.0 or float(value) >= 45.0
                for value in slope_curriculum_degrees
            ):
                raise ValueError(
                    "terrain.slope_curriculum_degrees must contain angles in [0, 45)"
                )
            slope_level = min(
                int(round(float(difficulty) * float(self.cfg.num_rows))),
                len(slope_curriculum_degrees) - 1,
            )
            slope = float(
                np.tan(np.deg2rad(float(slope_curriculum_degrees[slope_level])))
            )

        def longitudinal_slope_course(terrain, signed_slope, rough=False):
            """Build an opt-in approach/ramp/plateau/return course along +x."""
            approach_m = float(
                getattr(self.cfg, "longitudinal_slope_approach_m", 1.5)
            )
            ramp_m = float(getattr(self.cfg, "longitudinal_slope_ramp_m", 2.0))
            plateau_m = float(
                getattr(self.cfg, "longitudinal_slope_plateau_m", 1.0)
            )
            course_m = approach_m + 2.0 * ramp_m + plateau_m
            terrain_length_m = terrain.length * terrain.horizontal_scale
            if min(approach_m, ramp_m, plateau_m) <= 0.0:
                raise ValueError(
                    "longitudinal slope course lengths must all be positive"
                )
            if course_m > terrain_length_m - terrain.horizontal_scale:
                raise ValueError(
                    "longitudinal slope course does not fit in the terrain tile"
                )

            x_m = np.arange(terrain.length, dtype=np.float64) * (
                terrain.horizontal_scale
            )
            ramp_up_end = approach_m + ramp_m
            plateau_end = ramp_up_end + plateau_m
            ramp_down_end = plateau_end + ramp_m
            height_m = np.zeros_like(x_m)
            up = (x_m >= approach_m) & (x_m < ramp_up_end)
            top = (x_m >= ramp_up_end) & (x_m < plateau_end)
            down = (x_m >= plateau_end) & (x_m < ramp_down_end)
            peak_m = float(signed_slope) * ramp_m
            height_m[up] = float(signed_slope) * (x_m[up] - approach_m)
            height_m[top] = peak_m
            height_m[down] = peak_m - float(signed_slope) * (
                x_m[down] - plateau_end
            )
            height_cells = np.rint(height_m / terrain.vertical_scale).astype(
                np.int16
            )
            terrain.height_field_raw[:] = height_cells[:, None]
            if rough:
                terrain_utils.random_uniform_terrain(
                    terrain,
                    min_height=-0.05,
                    max_height=0.05,
                    step=0.005,
                    downsampled_scale=0.2,
                )

            spawn_x_m = float(
                getattr(
                    self.cfg,
                    "longitudinal_slope_spawn_x_m",
                    approach_m * 0.5,
                )
            )
            if not 0.0 <= spawn_x_m < approach_m:
                raise ValueError(
                    "terrain.longitudinal_slope_spawn_x_m must lie on the approach"
                )
            terrain.spawn_xy_m = (spawn_x_m, terrain.width * terrain.horizontal_scale * 0.5)

        def longitudinal_stair_course(terrain, step_width, step_height):
            """Build an opt-in +x approach/stairs/top sequence.

            The legacy pyramid staircase has a useful approach platform but no
            top-platform hand-off in the commanded direction.  V19 needs both
            transitions in one episode, so it uses this course while all older
            tasks retain the legacy generator byte-for-byte.
            """
            approach_m = float(getattr(
                self.cfg, "longitudinal_stair_approach_m", 0.75
            ))
            top_m = float(getattr(
                self.cfg, "longitudinal_stair_top_platform_m", 0.75
            ))
            spawn_x_m = float(getattr(
                self.cfg, "longitudinal_stair_spawn_x_m", 0.30
            ))
            spawn_xy_range = getattr(self.cfg, "spawn_xy_range_m", 1.0)
            spawn_x_jitter_m = (
                float(spawn_xy_range[0])
                if isinstance(spawn_xy_range, (list, tuple))
                else float(spawn_xy_range)
            )
            min_spawn_clearance_m = float(getattr(
                self.cfg,
                "longitudinal_stair_min_spawn_clearance_m",
                0.0,
            ))
            num_steps = int(getattr(
                self.cfg, "longitudinal_stair_num_steps", 6
            ))
            width_m = abs(float(step_width))
            height_m = abs(float(step_height))
            terrain_length_m = terrain.length * terrain.horizontal_scale
            course_end_m = approach_m + num_steps * width_m
            if (
                num_steps <= 0
                or not 0.0 <= spawn_x_m < approach_m
                or course_end_m + top_m > terrain_length_m
            ):
                raise ValueError(
                    "longitudinal stair approach/steps/top do not fit tile"
                )
            if spawn_x_m - spawn_x_jitter_m < min_spawn_clearance_m:
                raise ValueError(
                    "longitudinal stair spawn is too close to the previous "
                    "terrain row: spawn_x_m - x_jitter must be at least "
                    "longitudinal_stair_min_spawn_clearance_m"
                )
            x_m = np.arange(terrain.length, dtype=np.float64) * (
                terrain.horizontal_scale
            )
            crossed = np.floor(
                (x_m - approach_m) / width_m
            ).astype(np.int32) + 1
            crossed = np.clip(crossed, 0, num_steps)
            if float(step_height) < 0.0:  # metadata convention: stair ascent
                profile_m = crossed.astype(np.float64) * height_m
            else:  # start high, then descend toward the final platform
                profile_m = (num_steps - crossed).astype(np.float64) * height_m
            terrain.height_field_raw[:] = np.rint(
                profile_m / terrain.vertical_scale
            ).astype(np.int16)[:, None]
            terrain.spawn_xy_m = (
                spawn_x_m,
                terrain.width * terrain.horizontal_scale * 0.5,
            )
            terrain.stair_metadata = {
                "step_width": width_m,
                "step_height": float(step_height),
                # In the longitudinal course this field is the exact +x
                # offset from spawn origin to the first face.
                "platform_half_extent": approach_m - spawn_x_m,
                "num_steps": num_steps,
            }

        def sample_centered_stair_geometry():
            """Sample a discrete centimetre grid expanding around two anchors."""
            centers = getattr(self.cfg, "stair_geometry_centers_m", None)
            if centers is None:
                return None
            if len(centers) != 2 or any(
                len(center) != 2
                or float(center[0]) <= 0.0
                or float(center[1]) <= 0.0
                for center in centers
            ):
                raise ValueError(
                    "terrain.stair_geometry_centers_m must be two positive "
                    "[height, tread_depth] pairs"
                )
            increment_m = float(
                getattr(self.cfg, "stair_geometry_increment_m", 0.01)
            )
            max_offset = int(
                getattr(self.cfg, "stair_geometry_max_offset_steps", 3)
            )
            if increment_m <= 0.0 or max_offset < 0:
                raise ValueError(
                    "stair geometry increment must be positive and max offset nonnegative"
                )
            # Curriculum difficulty is row / num_rows. Multiplication recovers
            # the row index. An opt-in table can repeat radii so expansion is
            # deliberately gradual (for example 0,1,1,2,2,3,3 cm).
            terrain_level = int(
                round(float(difficulty) * float(self.cfg.num_rows))
            )
            radius_by_level = getattr(
                self.cfg, "stair_geometry_radius_steps_by_level", None
            )
            if radius_by_level is None:
                radius = min(max_offset, terrain_level)
            else:
                if not radius_by_level or any(
                    int(value) < 0 or int(value) > max_offset
                    for value in radius_by_level
                ):
                    raise ValueError(
                        "terrain.stair_geometry_radius_steps_by_level must "
                        "contain offsets within [0, max_offset]"
                    )
                radius = int(
                    radius_by_level[min(terrain_level, len(radius_by_level) - 1)]
                )
            if getattr(
                self.cfg, "stair_geometry_alternate_centers_by_column", False
            ):
                column = int(
                    np.floor(float(choice) * float(self.cfg.num_cols))
                )
                center = centers[column % len(centers)]
            else:
                center = centers[int(np.random.randint(0, len(centers)))]
            height_offset = int(np.random.randint(-radius, radius + 1))
            width_offset = int(np.random.randint(-radius, radius + 1))
            height = float(center[0]) + height_offset * increment_m
            width = float(center[1]) + width_offset * increment_m
            if height <= 0.0 or width <= 0.0:
                raise ValueError("sampled stair geometry must remain positive")
            return height, width

        def curriculum_range(ranges, name):
            thresholds = tuple(
                float(value)
                for value in getattr(
                    self.cfg,
                    "stair_geometry_curriculum_stage_thresholds",
                    (),
                )
            )
            if any(
                threshold < 0.0 or threshold > 1.0
                for threshold in thresholds
            ) or any(
                thresholds[index] >= thresholds[index + 1]
                for index in range(len(thresholds) - 1)
            ):
                raise ValueError(
                    "terrain.stair_geometry_curriculum_stage_thresholds "
                    "must be strictly increasing values in [0, 1]"
                )
            if len(ranges) != len(thresholds) + 1:
                raise ValueError(
                    f"terrain.{name} must contain one range per geometry "
                    "curriculum stage"
                )
            stage = sum(float(difficulty) >= value for value in thresholds)
            bounds = ranges[stage]
            if (
                len(bounds) != 2
                or float(bounds[0]) <= 0.0
                or float(bounds[1]) < float(bounds[0])
            ):
                raise ValueError(
                    f"terrain.{name} entries must be positive [min, max]"
                )
            return float(bounds[0]), float(bounds[1])

        def sample_step_width(bounds):
            width_low, width_high = float(bounds[0]), float(bounds[1])
            if getattr(self.cfg, "stair_round_step_width_to_grid", False):
                # Sample physical grid cells uniformly.  Sampling a continuous
                # value and rounding afterwards would give the two endpoint
                # bins only half the probability of the interior bins.
                width_cell_low = max(
                    1,
                    int(np.ceil(width_low / terrain.horizontal_scale - 1.0e-6)),
                )
                width_cell_high = max(
                    width_cell_low,
                    int(np.floor(width_high / terrain.horizontal_scale + 1.0e-6)),
                )
                return float(
                    np.random.randint(width_cell_low, width_cell_high + 1)
                    * terrain.horizontal_scale
                )
            return float(np.random.uniform(width_low, width_high))

        height_curriculum_ranges = getattr(
            self.cfg, "stair_step_height_curriculum_ranges", None
        )
        stair_step_height_range = getattr(
            self.cfg, "stair_step_height_range", None
        )
        if height_curriculum_ranges is not None:
            height_low, height_high = curriculum_range(
                height_curriculum_ranges,
                "stair_step_height_curriculum_ranges",
            )
            hard_bias_probability = float(
                getattr(
                    self.cfg,
                    "stair_step_height_hard_bias_probability",
                    0.0,
                )
            )
            if not 0.0 <= hard_bias_probability <= 1.0:
                raise ValueError(
                    "terrain.stair_step_height_hard_bias_probability must be "
                    "in [0, 1]"
                )
            if np.random.uniform() < hard_bias_probability:
                hard_band = max(
                    float(
                        getattr(
                            self.cfg,
                            "stair_step_height_hard_band_m",
                            height_high - height_low,
                        )
                    ),
                    0.0,
                )
                height_low = max(height_low, height_high - hard_band)
            step_height = float(np.random.uniform(height_low, height_high))
        elif stair_step_height_range is None:
            # Preserve the historical terrain contract for every existing
            # task.  Opt-in tasks can use stair_step_height_range to make the
            # last curriculum row reach an exact physical height.
            step_height = 0.05 + 0.18 * difficulty
        else:
            if len(stair_step_height_range) != 2:
                raise ValueError(
                    "terrain.stair_step_height_range must contain two values"
                )
            min_step_height = float(stair_step_height_range[0])
            max_step_height = float(stair_step_height_range[1])
            if not 0.0 < min_step_height <= max_step_height:
                raise ValueError(
                    "terrain.stair_step_height_range must be positive [min, max]"
                )
            # Curriculum passes row / num_rows, so its largest difficulty is
            # (num_rows - 1) / num_rows rather than 1.0.  Normalize that value
            # explicitly so the hardest row reaches max_step_height.
            max_curriculum_difficulty = max(
                (float(self.cfg.num_rows) - 1.0) / float(self.cfg.num_rows),
                1.0e-6,
            )
            height_progress = np.clip(
                float(difficulty) / max_curriculum_difficulty, 0.0, 1.0
            )
            step_height = min_step_height + height_progress * (
                max_step_height - min_step_height
            )
        step_height_scale_range = getattr(
            self.cfg, "stair_step_height_scale_range", (1.0, 1.0)
        )
        if len(step_height_scale_range) != 2:
            raise ValueError(
                "terrain.stair_step_height_scale_range must contain two values"
            )
        if tuple(float(value) for value in step_height_scale_range) != (1.0, 1.0):
            step_height *= np.random.uniform(*step_height_scale_range)
        width_curriculum_ranges = getattr(
            self.cfg, "stair_step_width_curriculum_ranges", None
        )
        step_width_range = getattr(self.cfg, "stair_step_width_range", None)
        if width_curriculum_ranges is not None:
            step_width = sample_step_width(
                curriculum_range(
                    width_curriculum_ranges,
                    "stair_step_width_curriculum_ranges",
                )
            )
        elif step_width_range is not None:
            if (
                len(step_width_range) != 2
                or float(step_width_range[0]) <= 0.0
                or float(step_width_range[1]) < float(step_width_range[0])
            ):
                raise ValueError(
                    "terrain.stair_step_width_range must be positive [min, max]"
                )
            step_width = sample_step_width(step_width_range)
        else:
            step_width_choices = getattr(
                self.cfg, "stair_step_width_choices", (0.31,)
            )
            if not step_width_choices or any(
                float(value) <= 0.0 for value in step_width_choices
            ):
                raise ValueError(
                    "terrain.stair_step_width_choices must contain positive values"
                )
            step_width = (
                float(step_width_choices[0])
                if len(step_width_choices) == 1
                else float(np.random.choice(step_width_choices))
            )
        # Opt-in deployment anchor for ascent tiles.  The remaining tiles keep
        # the broad randomized geometry above, so specializing for the rough-4
        # 0.30 x 0.20 m staircase does not remove geometric robustness.
        stair_up_anchor_probability = float(
            getattr(self.cfg, "stair_up_anchor_probability", 0.0)
        )
        if not 0.0 <= stair_up_anchor_probability <= 1.0:
            raise ValueError("terrain.stair_up_anchor_probability must be in [0, 1]")
        is_stair_up = (
            len(self.proportions) >= 3
            and choice >= self.proportions[1]
            and choice < self.proportions[2]
        )
        is_stair = (
            len(self.proportions) >= 4
            and choice >= self.proportions[1]
            and choice < self.proportions[3]
        )
        centered_stair_geometry = (
            sample_centered_stair_geometry() if is_stair else None
        )
        if centered_stair_geometry is not None:
            step_height, step_width = centered_stair_geometry
        if is_stair_up and np.random.uniform() < stair_up_anchor_probability:
            step_width = float(
                getattr(self.cfg, "stair_up_anchor_step_width", 0.30)
            )
            step_height = float(
                getattr(self.cfg, "stair_up_anchor_step_height", 0.20)
            )
            if step_width <= 0.0 or step_height <= 0.0:
                raise ValueError(
                    "stair-up anchor width and height must both be positive"
                )
        extreme_probability = float(
            getattr(
                self.cfg,
                "stair_up_extreme_geometry_probability",
                0.0,
            )
        )
        if not 0.0 <= extreme_probability <= 1.0:
            raise ValueError(
                "terrain.stair_up_extreme_geometry_probability must be in [0, 1]"
            )
        terrain_level = int(
            round(float(difficulty) * float(self.cfg.num_rows))
        )
        extreme_min_level = int(
            getattr(self.cfg, "stair_up_extreme_geometry_min_level", 0)
        )
        if (
            is_stair_up
            and terrain_level >= extreme_min_level
            and np.random.uniform() < extreme_probability
        ):
            extreme_height_range = getattr(
                self.cfg,
                "stair_up_extreme_step_height_range",
                (step_height, step_height),
            )
            if (
                len(extreme_height_range) != 2
                or float(extreme_height_range[0]) <= 0.0
                or float(extreme_height_range[1])
                < float(extreme_height_range[0])
            ):
                raise ValueError(
                    "terrain.stair_up_extreme_step_height_range must be "
                    "positive [min, max]"
                )
            step_height = float(np.random.uniform(*extreme_height_range))
            extreme_width_range = getattr(
                self.cfg,
                "stair_up_extreme_step_width_range",
                (step_width, step_width),
            )
            if (
                len(extreme_width_range) != 2
                or float(extreme_width_range[0]) <= 0.0
                or float(extreme_width_range[1])
                < float(extreme_width_range[0])
            ):
                raise ValueError(
                    "terrain.stair_up_extreme_step_width_range must be "
                    "positive [min, max]"
                )
            step_width = sample_step_width(extreme_width_range)
        discrete_obstacles_height = 0.05 + difficulty * 0.2
        stepping_stones_size = 1.5 * (1.05 - difficulty)
        stone_distance = 0.05 if difficulty==0 else 0.1
        gap_size = 1. * difficulty
        pit_depth = 1. * difficulty
        if choice < self.proportions[0]:
            smooth_width = float(self.proportions[0])
            flat_fraction = float(
                getattr(self.cfg, "flat_fraction_within_smooth", 0.0)
            )
            if not 0.0 <= flat_fraction < 1.0:
                raise ValueError(
                    "terrain.flat_fraction_within_smooth must be in [0, 1)"
                )
            flat_end = smooth_width * flat_fraction
            if choice < flat_end:
                # A zero height field is an explicit flat trimesh tile. Keeping
                # it in this first bucket preserves all stair-band indexing.
                terrain.category_id = 0
            else:
                terrain.category_id = 1
                nonflat_width = max(smooth_width - flat_end, 1.0e-9)
                local = (float(choice) - flat_end) / nonflat_width
                if local < 0.5:
                    slope *= -1
                if getattr(
                    self.cfg, "longitudinal_slope_course_enabled", False
                ):
                    longitudinal_slope_course(terrain, slope, rough=False)
                else:
                    terrain_utils.pyramid_sloped_terrain(
                        terrain, slope=slope, platform_size=3.
                    )
        elif choice < self.proportions[1]:
            terrain.category_id = 2
            if getattr(self.cfg, "rough_slope_bidirectional", False):
                rough_start = float(self.proportions[0])
                rough_width = max(
                    float(self.proportions[1]) - rough_start, 1.0e-9
                )
                if (float(choice) - rough_start) / rough_width < 0.5:
                    slope *= -1
            if getattr(self.cfg, "longitudinal_slope_course_enabled", False):
                longitudinal_slope_course(terrain, slope, rough=True)
            else:
                terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
                terrain_utils.random_uniform_terrain(terrain, min_height=-0.05, max_height=0.05, step=0.005, downsampled_scale=0.2)
        elif choice < self.proportions[3]:
            if choice<self.proportions[2]:
                step_height *= -1
            stair_platform_size_m = float(
                getattr(self.cfg, "stair_platform_size_m", 3.0)
            )
            if stair_platform_size_m <= 0.0:
                raise ValueError("terrain.stair_platform_size_m must be positive")
            if getattr(self.cfg, "stair_round_step_width_to_grid", False):
                step_width_cells = max(
                    1, int(round(step_width / terrain.horizontal_scale))
                )
                generated_step_width = (
                    step_width_cells * terrain.horizontal_scale
                )
            else:
                # Preserve the historical Isaac Gym truncation for legacy
                # tasks/checkpoints.  New riser-safe tasks opt into rounding
                # so nominal 0.30 m remains three 0.10 m cells.
                step_width_cells = max(
                    1, int(step_width / terrain.horizontal_scale)
                )
                generated_step_width = step_width
            if getattr(self.cfg, "stair_round_step_height_to_grid", False):
                step_height_cells = int(round(step_height / terrain.vertical_scale))
                generated_step_height = (
                    step_height_cells * terrain.vertical_scale
                )
            else:
                step_height_cells = int(step_height / terrain.vertical_scale)
                generated_step_height = step_height
            terrain.category_id = 3 if step_height < 0.0 else 4
            if getattr(
                self.cfg, "longitudinal_stair_course_enabled", False
            ):
                longitudinal_stair_course(
                    terrain, generated_step_width, generated_step_height
                )
            else:
                fixed_steps = int(getattr(self.cfg, "stair_num_steps", 0) or 0)
                if fixed_steps > 0:
                    # Opt-in: exactly this many steps per side; the centre
                    # platform takes whatever the tile leaves over.
                    platform_cells = (
                        min(terrain.width, terrain.length)
                        - 2 * fixed_steps * step_width_cells
                    )
                    min_platform_m = float(
                        getattr(self.cfg, "stair_min_platform_size_m", 1.0)
                    )
                    if platform_cells * terrain.horizontal_scale < min_platform_m - 1.0e-9:
                        raise ValueError(
                            f"{fixed_steps} steps of {generated_step_width:.2f} m leave a "
                            f"{platform_cells * terrain.horizontal_scale:.2f} m platform "
                            f"(< stair_min_platform_size_m {min_platform_m:.2f})"
                        )
                    # The generator truncates platform_size to cells; +0.5 cell
                    # makes it stop after exactly fixed_steps steps.
                    stair_platform_size_m = (
                        platform_cells + 0.5
                    ) * terrain.horizontal_scale
                else:
                    platform_cells = int(
                        round(stair_platform_size_m / terrain.horizontal_scale)
                    )
                remaining_cells = min(terrain.width, terrain.length)
                num_steps = 0
                while remaining_cells > platform_cells:
                    remaining_cells -= 2 * step_width_cells
                    num_steps += 1
                # Store the discretized values actually consumed by Isaac Gym.
                terrain.stair_metadata = {
                    "step_width": (
                        step_width_cells * terrain.horizontal_scale
                    ),
                    "step_height": (
                        step_height_cells * terrain.vertical_scale
                    ),
                    "platform_half_extent": (
                        0.5 * remaining_cells * terrain.horizontal_scale
                    ),
                    "num_steps": num_steps,
                }
                generator_width = generated_step_width
                generator_height = generated_step_height
                if getattr(self.cfg, "stair_generator_exact_cells", False):
                    # pyramid_stairs_terrain converts back with int(), which
                    # truncates e.g. 0.145 / 0.005 = 28.999... to 28 cells and
                    # builds 5 mm lower risers than the metadata records.  A
                    # quarter-cell offset makes the truncation land exactly.
                    generator_width = (
                        step_width_cells + 0.25
                    ) * terrain.horizontal_scale
                    generator_height = (
                        step_height_cells + 0.25 * np.sign(step_height_cells)
                    ) * terrain.vertical_scale
                terrain_utils.pyramid_stairs_terrain(
                    terrain,
                    step_width=generator_width,
                    step_height=generator_height,
                    platform_size=stair_platform_size_m,
                )
        elif choice < self.proportions[4]:
            terrain.category_id = 5
            num_rectangles = 20
            rectangle_min_size = 1.
            rectangle_max_size = 2.
            terrain_utils.discrete_obstacles_terrain(terrain, discrete_obstacles_height, rectangle_min_size, rectangle_max_size, num_rectangles, platform_size=3.)
        elif choice < self.proportions[5]:
            terrain.category_id = 6
            terrain_utils.stepping_stones_terrain(terrain, stone_size=stepping_stones_size, stone_distance=stone_distance, max_height=0., platform_size=4.)
        elif choice < self.proportions[6]:
            terrain.category_id = 7
            gap_terrain(terrain, gap_size=gap_size, platform_size=3.)
        else:
            terrain.category_id = 8
            pit_terrain(terrain, depth=pit_depth, platform_size=4.)

        return terrain

    def add_terrain_to_map(self, terrain, row, col):
        i = row
        j = col
        # map coordinate system
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x: end_x, start_y:end_y] = terrain.height_field_raw

        spawn_xy_m = getattr(terrain, "spawn_xy_m", None)
        if spawn_xy_m is None:
            local_origin_x = self.env_length * 0.5
            local_origin_y = self.env_width * 0.5
            # The spawn height is the MAXIMUM over this window, so the window
            # must stay inside the pyramid's central platform or every reset
            # starts one step too high.  Opt-in tasks with a small platform
            # shrink it; the 1.0 m default keeps every existing task unchanged.
            origin_height_radius_m = float(
                getattr(self.cfg, "origin_height_radius_m", 1.0)
            )
        else:
            local_origin_x = float(spawn_xy_m[0])
            local_origin_y = float(spawn_xy_m[1])
            # The course spawn is deliberately on its flat approach.  A small
            # window prevents the upcoming ramp peak from lifting the robot's
            # reset z while still tolerating grid rounding.
            origin_height_radius_m = 0.1
        env_origin_x = i * self.env_length + local_origin_x
        env_origin_y = j * self.env_width + local_origin_y
        x1 = max(0, int((local_origin_x - origin_height_radius_m) / terrain.horizontal_scale))
        x2 = min(terrain.length, int((local_origin_x + origin_height_radius_m) / terrain.horizontal_scale))
        y1 = max(0, int((local_origin_y - origin_height_radius_m) / terrain.horizontal_scale))
        y2 = min(terrain.width, int((local_origin_y + origin_height_radius_m) / terrain.horizontal_scale))
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2])*terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]

        stair_metadata = getattr(terrain, "stair_metadata", None)
        category_id = int(getattr(terrain, "category_id", -1))
        if category_id < 0 and stair_metadata is not None:
            category_id = (
                3 if float(stair_metadata["step_height"]) < 0.0 else 4
            )
        self.terrain_category[i, j] = category_id
        if stair_metadata is not None:
            self.stair_mask[i, j] = True
            self.stair_step_width[i, j] = stair_metadata["step_width"]
            self.stair_step_height[i, j] = stair_metadata["step_height"]
            self.stair_platform_half_extent[i, j] = stair_metadata[
                "platform_half_extent"
            ]
            self.stair_num_steps[i, j] = stair_metadata["num_steps"]

def gap_terrain(terrain, gap_size, platform_size=1.):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size

    terrain.height_field_raw[center_x-x2 : center_x + x2, center_y-y2 : center_y + y2] = -1000
    terrain.height_field_raw[center_x-x1 : center_x + x1, center_y-y1 : center_y + y1] = 0

def pit_terrain(terrain, depth, platform_size=1.):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth
