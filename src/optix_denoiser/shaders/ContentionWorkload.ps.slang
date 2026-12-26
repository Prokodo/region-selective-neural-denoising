#ifndef WORKLOAD_ITERATIONS
#define WORKLOAD_ITERATIONS 96
#endif

// Match the output signature of Core/Pass/FullScreenPass.vs.slang.
// The vertex shader does not export a shared FullScreenPassVsOut type.
struct ContentionWorkloadVsOut {
    float2 texC : TEXCOORD;
    #ifndef _VIEWPORT_MASK
        float4 posH : SV_POSITION;
    #else
        float4 posH : POSITION;
    #endif
};

float4 main(ContentionWorkloadVsOut vsOut) : SV_TARGET0 {
    float4 value = float4(vsOut.posH.xy * 0.001, 0.125, 0.5);
    // Each iteration consumes the preceding result. The offscreen target keeps
    // this dependency chain live without feeding it into the denoiser.
    [loop]
    for (uint i = 0; i < WORKLOAD_ITERATIONS; ++i) {
        float4 permuted = value.yzwx;
        value = frac(permuted * float4(1.00013, 0.99979, 1.00007, 0.99991) + value * 0.00037 + float(i) * 0.000001);
    }
    return float4(value.xyz, 1.0);
}
