// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Opacity + scale regularization gradients (int64 fixed-point).

#include "../common/types.slang"
#include "../common/math.slang"

#include "common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void addRegularization(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<fixed_t> grad_opacity,
    RWStructuredBuffer<fixed_t> grad_log_scale_x,
    RWStructuredBuffer<fixed_t> grad_log_scale_y,
    RWStructuredBuffer<fixed_t> grad_log_scale_z,
    StructuredBuffer<uint> cluster_visible,
    uniform float w_opacity,
    uniform float w_scale,
    uniform float w_anisotropy,
    uniform float log_max_anisotropy)
{
    uint i = dtid.x;
    uint n = num_gaussians_counter[0];
    if (i >= n) return;
    if (cluster_visible[i / CLUSTER_SIZE] == 0u) return;

    float inv_n = 1.0 / float(max(n, 1u));

    Gaussian3D g = gaussians[i];

    if (w_opacity > 0.0)
    {
        float sig = sigmoid(g.opacity);
        float d_opa = w_opacity * sig * (1.0 - sig) * inv_n;
        InterlockedAdd(grad_opacity[i], toFixed(d_opa));
    }

    if (w_scale > 0.0)
    {
        float3 scale = exp(g.log_scale);
        float3 d_scale = w_scale * scale * inv_n;
        InterlockedAdd(grad_log_scale_x[i], toFixed(d_scale.x));
        InterlockedAdd(grad_log_scale_y[i], toFixed(d_scale.y));
        InterlockedAdd(grad_log_scale_z[i], toFixed(d_scale.z));
    }

    // Elongation penalty on log(s_max / s_min) above log(max_anisotropy): pulls the longest axis
    // in and the shortest out by the same constant amount (log space keeps it bounded for needles).
    if (w_anisotropy > 0.0)
    {
        float3 ls = g.log_scale;
        uint hi = ls.x >= ls.y ? (ls.x >= ls.z ? 0u : 2u) : (ls.y >= ls.z ? 1u : 2u);
        uint lo = ls.x < ls.y ? (ls.x < ls.z ? 0u : 2u) : (ls.y < ls.z ? 1u : 2u);
        if (hi != lo && ls[hi] - ls[lo] > log_max_anisotropy)
        {
            fixed_t d = toFixed(w_anisotropy * inv_n);
            if (hi == 0u) InterlockedAdd(grad_log_scale_x[i], d);
            else if (hi == 1u) InterlockedAdd(grad_log_scale_y[i], d);
            else InterlockedAdd(grad_log_scale_z[i], d);
            if (lo == 0u) InterlockedAdd(grad_log_scale_x[i], -d);
            else if (lo == 1u) InterlockedAdd(grad_log_scale_y[i], -d);
            else InterlockedAdd(grad_log_scale_z[i], -d);
        }
    }
}
