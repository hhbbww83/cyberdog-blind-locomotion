// Modified for CyberDog blind locomotion and offline policy checks.
/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */

#include "observation_buffer.hpp"
#include <stdexcept>
#include <algorithm>

ObservationBuffer::ObservationBuffer()
{
}

ObservationBuffer::ObservationBuffer(int num_envs,
                                     const std::vector<int>& obs_dims,
                                     int history_length,
                                     const std::string& priority)
    : num_envs(num_envs),
      obs_dims(obs_dims),
      history_length(history_length),
      priority(priority)
{
    if (num_envs <= 0 || history_length <= 0)
    {
        throw std::invalid_argument("num_envs and history_length must be positive");
    }

    for (int dim : obs_dims)
    {
        if (dim <= 0)
        {
            throw std::invalid_argument("All observation dimensions must be positive");
        }
        num_obs += dim;
    }

    num_obs_total = num_obs;
    if (num_obs_total <= 0)
    {
        throw std::runtime_error("Invalid total observation dimension");
    }

    // Initialize buffer: [env][time][obs]
    obs_buf.resize(num_envs);
    for (int env_idx = 0; env_idx < num_envs; ++env_idx)
    {
        obs_buf[env_idx].resize(history_length);
        for (int t = 0; t < history_length; ++t)
        {
            obs_buf[env_idx][t].resize(num_obs_total, 0.0f);
        }
    }
}

void ObservationBuffer::reset(std::vector<int> reset_idxs, const std::vector<float>& new_obs)
{
    if (obs_buf.empty())
    {
        return;
    }

    // Reset observation buffer for specified environments
    for (int env_idx : reset_idxs)
    {
        if (env_idx >= 0 && env_idx < num_envs)
        {
            // Copy new observation data to all time steps
            for (int t = 0; t < history_length; ++t)
            {
                for (int i = 0; i < num_obs_total && i < static_cast<int>(new_obs.size()); ++i)
                {
                    obs_buf[env_idx][t][i] = new_obs[i];
                }
            }
        }
    }
}

void ObservationBuffer::insert(const std::vector<float>& new_obs)
{
    if (obs_buf.empty() || new_obs.size() != static_cast<size_t>(num_obs_total))
    {
        return;
    }

    // Shift historical observations forward by one position for all environments
    for (int env_idx = 0; env_idx < num_envs; ++env_idx)
    {
        // Move from back to front to avoid overwriting
        for (int t = history_length - 1; t > 0; --t)
        {
            obs_buf[env_idx][t] = obs_buf[env_idx][t - 1];
        }

        // Insert new observation at the first position
        obs_buf[env_idx][0] = new_obs;
    }
}

/**
 * @brief Gets history of observations indexed by obs_ids.
 *
 * @param obs_ids An array of integers with which to index the desired
 *                observations, where 0 is the latest observation and
 *                history_length - 1 is the oldest observation.
 * @return A vector containing the concatenated observations.
 */
std::vector<float> ObservationBuffer::get_obs_vec(std::vector<int> obs_ids)
{
    if (obs_buf.empty() || obs_ids.empty())
    {
        return std::vector<float>();
    }

    if (this->priority != "time" && this->priority != "term")
    {
        throw std::invalid_argument("Unknown observations_history_priority: " + this->priority);
    }


    // Validate priority early
    if (this->priority != "time" && this->priority != "term")
    {
        // You can also throw instead of returning empty, depending on your style:
        // throw std::invalid_argument("Unknown observations_history_priority: " + this->priority);
        return std::vector<float>();
    }

    // Filter valid time indices (obs_ids are time indices in BOTH modes)
    std::vector<int> valid_ids;
    valid_ids.reserve(obs_ids.size());
    for (int t : obs_ids)
    {
        if (t >= 0 && t < history_length)
        {
            valid_ids.push_back(t);
        }
    }

    if (valid_ids.empty())
    {
        return std::vector<float>();
    }

    // Calculate output size correctly
    // - "time": each time slice contributes full num_obs_total
    // - "term": current implementation outputs (term-major) but still for each time step,
    //          total per time step is also num_obs_total
    const int per_env_size = static_cast<int>(valid_ids.size()) * num_obs_total;
    if (per_env_size <= 0)
    {
        return std::vector<float>();
    }

    std::vector<float> output;
    output.reserve(static_cast<size_t>(num_envs) * static_cast<size_t>(per_env_size));

    if (this->priority == "time")
    {
        // Time priority: env -> time slices (in given order) -> full obs vector
        for (int env_idx = 0; env_idx < num_envs; ++env_idx)
        {
            for (int slice_idx : valid_ids)
            {
                // slice_idx=0 newest (at index 0), slice_idx=N oldest
                const auto& slice = obs_buf[env_idx][slice_idx];
                output.insert(output.end(), slice.begin(), slice.end());
            }
        }
    }
    else // "term"
    {
        // Term priority: env -> term -> time slices -> elements
        for (int env_idx = 0; env_idx < num_envs; ++env_idx)
        {
            int obs_offset = 0;
            for (size_t term_i = 0; term_i < obs_dims.size(); ++term_i)
            {
                const int dim = obs_dims[term_i];
                for (int step : valid_ids)
                {
                    const int time_offset = step;
                    for (int j = 0; j < dim; ++j)
                    {
                        output.push_back(obs_buf[env_idx][time_offset][obs_offset + j]);
                    }
                }
                obs_offset += dim;
            }
        }
    }

    return output;
}
