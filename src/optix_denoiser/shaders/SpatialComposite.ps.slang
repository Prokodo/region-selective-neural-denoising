cbuffer GlobalCB {
    uint2 gRoiOrigin;
    uint2 gRoiSize;
    uint gFeatherPixels;

    uint gUseTileMask;
    uint gTileMask;
    uint gGrid;
    uint gTileWidth;
    uint gTileHeight;
}

Texture2D<float4> gReprojected;
Texture2D<float4> gSpatialCandidate;

float4 main(float2 texC : TEXCOORD, float4 posH : SV_POSITION) : SV_Target0 {
    uint width, height, levels;
    gReprojected.GetDimensions(0, width, height, levels);
    const int2 pixel = clamp(int2(posH.xy), int2(0, 0), int2(width - 1, height - 1));
    const float4 base = gReprojected.Load(int3(pixel, 0));

    // A merged ROI can cover unselected tiles. Replace only the requested pixels.
    if (gUseTileMask != 0u) {
        const uint tileX = min(uint(pixel.x) / gTileWidth, gGrid - 1u);
        const uint tileY = min(uint(pixel.y) / gTileHeight, gGrid - 1u);

        const uint tileId = tileY * gGrid + tileX;
        return (gTileMask & (1u << tileId)) != 0u
            ? gSpatialCandidate.Load(int3(pixel, 0))
            : base;
    }

    const int2 local = pixel - int2(gRoiOrigin);
    if (local.x < 0 || local.y < 0 || local.x >= int(gRoiSize.x) || local.y >= int(gRoiSize.y)) {
        return base;
    }

    const float4 candidate = gSpatialCandidate.Load(int3(pixel, 0));
    // The halo supplies context to OptiX outside the output rectangle. Feathering
    // uses only pixels inside it, where both the candidate and the base exist.
    // The half-pixel shift measures from texel centers to the continuous boundary.
    const float edgeDistance = min(
        min(float(local.x) + 0.5, float(gRoiSize.x - uint(local.x)) - 0.5),
        min(float(local.y) + 0.5, float(gRoiSize.y - uint(local.y)) - 0.5)
    );

    // Use a cubic transition to soften the boundary without sampling outside the ROI.
    const float t = saturate(edgeDistance / max(1.0, float(gFeatherPixels)));
    const float weight = t * t * (3.0 - 2.0 * t);
    return lerp(base, candidate, weight);
}
