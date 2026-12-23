from ..data.geometry import spatial_candidate_regions, validate_regions


def _candidate_regions(config: dict, dataset: dict):
    reg = config["regions"]
    width, height = map(int, dataset["resolution"])
    alignment = int(config["oidn"]["expected_tile_alignment"])

    core_w = int(reg["crop_width"]) - 2 * int(reg["halo_each_side"])
    core_h = int(reg["crop_height"]) - 2 * int(reg["halo_each_side"])

    max_x = max(0, (width - int(reg["crop_width"])) // alignment * alignment)
    max_y = max(0, (height - int(reg["crop_height"])) // alignment * alignment)

    # Limit the grid to aligned crops that fit within the frame.
    safe_columns = min(int(reg["grid_columns"]), max_x // core_w + 1)
    safe_rows = min(int(reg["grid_rows"]), max_y // core_h + 1)

    regions = spatial_candidate_regions(
        width,
        height,
        int(reg["crop_width"]),
        int(reg["crop_height"]),
        int(reg["halo_each_side"]),
        alignment,
        safe_columns,
        safe_rows,
    )

    validate_regions(regions, width, height, int(config["oidn"]["expected_tile_alignment"]))
    return regions


def _region_dict(region) -> dict:
    return {
        "region_id": region.region_id,
        "input_rect": [region.input_rect.x, region.input_rect.y, region.input_rect.width, region.input_rect.height],
        "core_rect": [region.core_rect.x, region.core_rect.y, region.core_rect.width, region.core_rect.height],
    }


candidate_regions = _candidate_regions
region_dict = _region_dict
