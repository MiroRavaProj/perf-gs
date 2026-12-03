// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Viewer presentation: scales the rasterized sub-rect of ``output_image`` into the window's 3D viewport,
// composites it over the viewport background, and fills everything outside the viewport.
//
// ``output_image`` is allocated at the viewer's maximum render size; only its top-left
// ``src_size`` pixels hold this frame (adaptive resolution renders fewer pixels while moving).

float3 backgroundAt(float2 uv, float3 top, float3 bottom, float vignette)
{
    float3 c = lerp(top, bottom, saturate(uv.y));
    float2 d = uv - 0.5;
    c *= 1.0 - vignette * dot(d, d);
    return c;
}

float4 loadClamped(Texture2D<float4> image, int2 p, int2 size)
{
    return image.Load(int3(clamp(p, int2(0, 0), size - 1), 0));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void presentViewport(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> output_image,
    Texture2D<float4> compare_image, // before/after: shown left of ``compare_split``
    RWTexture2D<float4> present_image,
    uniform uint2 dst_size,
    uniform int4 viewport,          // x, y, w, h in window pixels
    uniform uint2 src_size,         // valid pixels of output_image this frame
    uniform uint has_scene,
    uniform float3 bg_top,
    uniform float3 bg_bottom,
    uniform float3 chrome,          // window area outside the viewport (behind the panels)
    uniform float vignette,
    uniform float compare_split,    // 0..1 of the viewport width; < 0 = no comparison
    uniform uint2 compare_size)
{
    uint2 p = dtid.xy;
    if (p.x >= dst_size.x || p.y >= dst_size.y) return;

    int2 local = int2(p) - viewport.xy;
    if (local.x < 0 || local.y < 0 || local.x >= viewport.z || local.y >= viewport.w)
    {
        present_image[p] = float4(chrome, 1.0);
        return;
    }

    float2 uv = (float2(local) + 0.5) / float2(viewport.zw);
    float3 bg = backgroundAt(uv, bg_top, bg_bottom, vignette);
    if (has_scene == 0)
    {
        present_image[p] = float4(bg, 1.0);
        return;
    }

    // Bilinear resample of the valid sub-rect (identity when src_size == viewport size).
    bool other = compare_split >= 0.0 && uv.x < compare_split;
    int2 size = other ? int2(compare_size) : int2(src_size);
    float2 s = uv * float2(size) - 0.5;
    int2 i0 = int2(floor(s));
    float2 f = s - float2(i0);
    float4 c;
    if (other)
    {
        float4 c00 = loadClamped(compare_image, i0, size);
        float4 c10 = loadClamped(compare_image, i0 + int2(1, 0), size);
        float4 c01 = loadClamped(compare_image, i0 + int2(0, 1), size);
        float4 c11 = loadClamped(compare_image, i0 + int2(1, 1), size);
        c = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    }
    else
    {
        float4 c00 = loadClamped(output_image, i0, size);
        float4 c10 = loadClamped(output_image, i0 + int2(1, 0), size);
        float4 c01 = loadClamped(output_image, i0 + int2(0, 1), size);
        float4 c11 = loadClamped(output_image, i0 + int2(1, 1), size);
        c = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    }

    // Colour is premultiplied by coverage (front-to-back blend), alpha = 1 - transmittance.
    float3 rgb = saturate(c.rgb + (1.0 - saturate(c.a)) * bg);
    if (compare_split >= 0.0 && abs(float(local.x) - compare_split * float(viewport.z)) < 1.0)
        rgb = float3(1.0, 1.0, 1.0);   // the divider
    present_image[p] = float4(rgb, 1.0);
}
