// Stored history and its source coordinates.
Texture2D<float4> gHistoryColor;
Texture2D<float2> gRunHistoryLinearZ;
Texture2D<float4> gRunHistoryPositionW;
Texture2D<float4> gPreviousSourceMap;

// Current frame inputs.
Texture2D<float4> gCurrentColor;
Texture2D<float2> gMotionVec;
Texture2D<float4> gCurrentPositionW;
Texture2D<float4> gMotionVecW;
Texture2D<float2> gCurrentLinearZ;

// Geometry from the preceding frame.
Texture2D<float2> gPreviousFrameLinearZ;
Texture2D<float4> gPreviousFramePositionW;

SamplerState gLinearSampler;
float4x4 gPreviousViewProjNoJitter;
float4x4 gRunViewProjNoJitter;

uint gHistoryAge;
uint gSpatialHistoryRebased;

struct ReprojectOutput {
    float4 color : SV_Target0;
    float4 sourceMap : SV_Target1;
    float valid : SV_Target2;
};

// Invalid history falls back to noisy color and clears the source mapping.
ReprojectOutput fallback(float4 currentColor) {
    ReprojectOutput result;
    result.color = currentColor;
    result.sourceMap = float4(0.0, 0.0, 0.0, 0.0);
    result.valid = 0.0;
    return result;
}

ReprojectOutput main(float2 texC : TEXCOORD, float4 posH : SV_POSITION) {
    uint width, height, levels;
    gHistoryColor.GetDimensions(0, width, height, levels);
    const int2 pixel = clamp(int2(posH.xy), int2(0, 0), int2(width - 1, height - 1));

    const float4 currentColor = gCurrentColor.Load(int3(pixel, 0));
    const float4 currentPositionW = gCurrentPositionW.Load(int3(pixel, 0));
    const float4 motionVecW = gMotionVecW.Load(int3(pixel, 0));
    const float2 motion = gMotionVec.Load(int3(pixel, 0));

    // Falcor stores motion from the current frame to the previous one.
    const float2 previousUv = texC + motion;
    if (currentPositionW.w <= 0.0 || !all(isfinite(currentPositionW)) || !all(isfinite(motionVecW)) || !all(isfinite(motion)) || !all(previousUv >= 0.0) || !all(previousUv < 1.0)) {
        return fallback(currentColor);
    }

    // Check the preceding surface before following the history mapping.
    const int2 previousPixel = clamp(int2(previousUv * float2(width, height)), int2(0, 0), int2(width - 1, height - 1));
    const float3 previousPositionW = currentPositionW.xyz + motionVecW.xyz;

    const float2 currentDepth = gCurrentLinearZ.Load(int3(pixel, 0));
    const float2 previousDepth = gPreviousFrameLinearZ.Load(int3(previousPixel, 0));
    const float4 previousPositionSample = gPreviousFramePositionW.Load(int3(previousPixel, 0));

    const float expectedPreviousZ = mul(gPreviousViewProjNoJitter, float4(previousPositionW, 1.0)).w;
    // Allow a depth-dependent error and account for the local depth variation.
    const float depthTolerance = max(0.01, abs(expectedPreviousZ) * 0.01 + max(currentDepth.y, previousDepth.y) * 2.0);
    const float worldTolerance = max(0.005, abs(expectedPreviousZ) * 0.005);

    const bool previousSurfaceValid = previousPositionSample.w > 0.0 && all(isfinite(previousPositionSample)) && length(previousPositionSample.xyz - previousPositionW) <= worldTolerance;
    const bool previousDepthValid =
        isfinite(currentDepth.x) && isfinite(currentDepth.y) && isfinite(previousDepth.x) && isfinite(previousDepth.y) &&
        isfinite(expectedPreviousZ) && currentDepth.x > 0.0 && previousDepth.x > 0.0 && expectedPreviousZ > 0.0 && abs(expectedPreviousZ - previousDepth.x) <= depthTolerance;

    if (!previousSurfaceValid || !previousDepthValid) {
        return fallback(currentColor);
    }

    // After a rebase, previousUv already refers to the current history anchor.
    float2 sourceUv = previousUv;
    if (gHistoryAge > 0 && gSpatialHistoryRebased == 0) {
        const float4 previousMapping = gPreviousSourceMap.Load(int3(previousPixel, 0));
        if (previousMapping.w <= 0.5 || !all(isfinite(previousMapping))) {
            return fallback(currentColor);
        }
        sourceUv = previousMapping.xy;
    }

    if (!all(sourceUv >= 0.0) || !all(sourceUv < 1.0)) {
        return fallback(currentColor);
    }

    // Validate the source against the geometry stored with the history image.
    const int2 sourcePixel = clamp(int2(sourceUv * float2(width, height)), int2(0, 0), int2(width - 1, height - 1));
    const float4 runPositionW = gRunHistoryPositionW.Load(int3(sourcePixel, 0));
    const float2 runDepth = gRunHistoryLinearZ.Load(int3(sourcePixel, 0));

    const float expectedRunZ = mul(gRunViewProjNoJitter, float4(runPositionW.xyz, 1.0)).w;
    const float runTolerance = max(0.01, abs(expectedRunZ) * 0.01 + runDepth.y * 2.0);
    if (runPositionW.w <= 0.0 || !all(isfinite(runPositionW)) || !all(isfinite(runDepth)) || !isfinite(expectedRunZ) || runDepth.x <= 0.0 || expectedRunZ <= 0.0 || abs(expectedRunZ - runDepth.x) > runTolerance) {
        return fallback(currentColor);
    }

    ReprojectOutput result;
    result.color = gHistoryColor.SampleLevel(gLinearSampler, sourceUv, 0.0);
    result.sourceMap = float4(sourceUv, 0.0, 1.0);
    result.valid = 1.0;
    return result;
}
