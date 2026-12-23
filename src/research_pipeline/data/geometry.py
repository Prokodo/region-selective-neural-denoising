from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    def validate(self, frame_width: int, frame_height: int) -> None:
        if min(self.x, self.y) < 0 or min(self.width, self.height) <= 0:
            raise ValueError(f"Invalid rectangle {self}")

        if self.x + self.width > frame_width or self.y + self.height > frame_height:
            raise ValueError(f"Rectangle outside frame: {self} vs {frame_width}x{frame_height}")


@dataclass(frozen=True)
class Region:
    region_id: int
    input_rect: Rect
    core_rect: Rect

    @property
    def input_pixels(self) -> int:
        return self.input_rect.area

    @property
    def core_pixels(self) -> int:
        return self.core_rect.area


def spatial_candidate_regions(
    frame_width: int,
    frame_height: int,
    crop_width: int,
    crop_height: int,
    halo: int,
    alignment: int,
    columns: int = 4,
    rows: int = 4,
) -> list[Region]:
    if columns < 1 or rows < 1:
        raise ValueError("grid dimensions must be positive")

    max_x = frame_width - crop_width
    max_y = frame_height - crop_height

    if max_x < 0 or max_y < 0:
        raise ValueError("crop is larger than the frame")

    xs = [round(i * max_x / max(columns - 1, 1) / alignment) * alignment for i in range(columns)]
    ys = [round(i * max_y / max(rows - 1, 1) / alignment) * alignment for i in range(rows)]
    xs = [min(x, max_x // alignment * alignment) for x in xs]
    ys = [min(y, max_y // alignment * alignment) for y in ys]
    regions = [
        region_from_crop(i, Rect(x, y, crop_width, crop_height), halo, frame_width, frame_height)
        for i, (y, x) in enumerate((y, x) for y in ys for x in xs)
    ]

    validate_regions(regions, frame_width, frame_height, alignment)
    return regions


def candidate_coverage_regions(
    frame_width: int,
    frame_height: int,
    crop_width: int,
    crop_height: int,
    halo: int,
    alignment: int,
    original_regions: list[Region],
    target_fraction: float = 0.5,
) -> dict[str, list[Region]]:
    """Build disjoint coverage candidates and the full image grid.

    Input windows clip at frame boundaries; only boundary windows may have a
    non-aligned extent. Partial final cores allow full in-frame coverage. Target
    sets preserve the original candidates and fill uncovered area toward the
    requested fraction with aligned, non-overlapping blocks no larger than the
    configured core; each region records its actual dimensions.
    """

    if not 0.0 < target_fraction < 1.0:
        raise ValueError("target_fraction must lie strictly between zero and one")

    if alignment <= 0:
        raise ValueError("alignment must be positive")

    core_width, core_height = crop_width - 2 * halo, crop_height - 2 * halo
    if core_width <= 0 or core_height <= 0:
        raise ValueError("halo leaves no region output core")

    def make_region(region_id: int, core: Rect) -> Region:
        core.validate(frame_width, frame_height)

        input_x = max(0, core.x - halo)
        input_y = max(0, core.y - halo)
        input_right = min(frame_width, core.x + core.width + halo)
        input_bottom = min(frame_height, core.y + core.height + halo)
        if input_x % alignment or input_y % alignment:
            raise ValueError(f"Coverage candidate input origin is not aligned to {alignment}: {core}")

        return Region(region_id, Rect(input_x, input_y, input_right - input_x, input_bottom - input_y), core)

    original = list(original_regions)
    validate_regions(original, frame_width, frame_height, alignment=1)

    # Preserve the original rectangles and partition uncovered pixels into aligned cores.
    # Unlike the pilot grid, the candidate actions themselves are nested across support levels.
    block = alignment
    block_width = (frame_width + block - 1) // block
    block_height = (frame_height + block - 1) // block
    occupied = [[False] * block_width for _ in range(block_height)]

    def mark_occupied(core: Rect) -> None:
        if core.x % block or core.y % block:
            raise ValueError(f"Candidate core origin must align to {block}px blocks: {core}")

        if core.x + core.width < frame_width and core.width % block:
            raise ValueError(f"Nonterminal candidate width must align to {block}px blocks: {core}")

        if core.y + core.height < frame_height and core.height % block:
            raise ValueError(f"Nonterminal candidate height must align to {block}px blocks: {core}")

        row_end = (core.y + core.height + block - 1) // block
        column_end = (core.x + core.width + block - 1) // block
        for row in range(core.y // block, row_end):
            for column in range(core.x // block, column_end):
                if occupied[row][column]:
                    raise ValueError(f"Original candidate cores overlap at {row * block},{column * block}")

                occupied[row][column] = True

    for region in original:
        mark_occupied(region.core_rect)

    def occupied_pixels() -> int:
        total = 0

        for row, values in enumerate(occupied):
            row_pixels = min(block, frame_height - row * block)

            for column, used in enumerate(values):
                if used:
                    total += row_pixels * min(block, frame_width - column * block)

        return total

    target_pixels = int(round(target_fraction * frame_width * frame_height))
    next_region_id = max([region.region_id for region in original], default=-1) + 1

    max_width_blocks = max(1, core_width // block)
    max_height_blocks = max(1, core_height // block)

    def largest_empty_rect(max_area_pixels: int | None = None) -> Rect | None:
        # Search aligned free runs for the largest rectangle; the cap avoids
        # overshooting a target, and coordinate tie-breaking keeps IDs reproducible.
        best = None

        for top in range(block_height):
            available = [True] * block_width

            for rect_height in range(1, min(max_height_blocks, block_height - top) + 1):
                row = occupied[top + rect_height - 1]
                available = [a and not used for a, used in zip(available, row)]

                column = 0
                while column < block_width:
                    if not available[column]:
                        column += 1
                        continue

                    end = column
                    while end < block_width and available[end]:
                        end += 1

                    for rect_width in range(1, min(max_width_blocks, end - column) + 1):
                        x, y = column * block, top * block
                        pixel_width = min(rect_width * block, frame_width - x)
                        pixel_height = min(rect_height * block, frame_height - y)
                        area = pixel_width * pixel_height
                        candidate = (area, top, column, rect_height, rect_width)

                        if max_area_pixels is not None and area > max_area_pixels:
                            continue

                        if best is None or candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1:] < best[1:]):
                            best = candidate

                    column = end

        if best is None:
            return None

        _area, top, left, rect_height, rect_width = best
        x, y = left * block, top * block

        return Rect(
            x, y,
            min(rect_width * block, frame_width - x),
            min(rect_height * block, frame_height - y),
        )

    def add_core(core: Rect, regions: list[Region]) -> None:
        nonlocal next_region_id

        regions.append(make_region(next_region_id, core))
        next_region_id += 1
        mark_occupied(core)

    target_50 = list(original)
    all_candidates = list(original)
    while occupied_pixels() < target_pixels:
        remaining = target_pixels - occupied_pixels()
        core = largest_empty_rect(remaining)

        if core is None:
            # The alignment grid cannot exactly fill the remaining target;
            # choose the smallest next rectangle and record actual coverage.
            candidates = []
            for top in range(block_height):
                available = [True] * block_width

                for rect_height in range(1, min(max_height_blocks, block_height - top) + 1):
                    row = occupied[top + rect_height - 1]
                    available = [a and not used for a, used in zip(available, row)]

                    for left in range(block_width):
                        if not available[left]:
                            continue

                        for rect_width in range(1, min(max_width_blocks, block_width - left) + 1):
                            if not all(available[left:left + rect_width]):
                                break

                            x, y = left * block, top * block
                            area = (
                                min(rect_width * block, frame_width - x)
                                * min(rect_height * block, frame_height - y)
                            )
                            candidates.append((area, top, left, rect_height, rect_width))

            if not candidates:
                break

            _area, top, left, rect_height, rect_width = min(candidates)
            x, y = left * block, top * block
            core = Rect(
                x, y,
                min(rect_width * block, frame_width - x),
                min(rect_height * block, frame_height - y),
            )

        add_core(core, target_50)
        all_candidates.append(target_50[-1])

    while occupied_pixels() < frame_width * frame_height:
        core = largest_empty_rect()
        if core is None:
            raise ValueError("Could not complete the nested candidate support to the full image")

        add_core(core, all_candidates)

    for label, regions in (("original", original), ("target_50", target_50), ("full_grid", all_candidates)):
        if len({region.region_id for region in regions}) != len(regions):
            raise ValueError(f"{label} coverage set contains duplicate region IDs")

    validate_regions(target_50, frame_width, frame_height, alignment=1)
    validate_regions(all_candidates, frame_width, frame_height, alignment=1)
    return {"original": original, "target_50": target_50, "full_grid": all_candidates}


def fixed_core_grid_coverage_regions(
    frame_width: int,
    frame_height: int,
    core_width: int,
    core_height: int,
    halo: int,
    alignment: int,
    original_regions: list[Region],
    target_fraction: float = 0.5,
) -> dict[str, list[Region]]:
    """Build nested support sets from one fixed, non-overlapping core grid.

    The core shape is fixed except at the clipped final row or column.
    ``original`` is the ranked prefix closest in area to registered support;
    ``target_50`` extends it to the prefix nearest the requested fraction.
    Ranking uses support overlap; reference values are never consulted.
    """

    if min(frame_width, frame_height, core_width, core_height) <= 0:
        raise ValueError("Frame and core dimensions must be positive")

    if halo < 0 or alignment <= 0 or not 0.0 < target_fraction < 1.0:
        raise ValueError("Invalid halo, alignment, or target coverage fraction")

    validate_regions(original_regions, frame_width, frame_height, alignment=1)

    full_grid: list[Region] = []
    columns = (frame_width + core_width - 1) // core_width
    rows = (frame_height + core_height - 1) // core_height
    for row in range(rows):
        y = row * core_height

        for column in range(columns):
            x = column * core_width
            core = Rect(x, y, min(core_width, frame_width - x), min(core_height, frame_height - y))

            input_x, input_y = max(0, x - halo), max(0, y - halo)
            input_right = min(frame_width, core.x + core.width + halo)
            input_bottom = min(frame_height, core.y + core.height + halo)

            region = Region(
                row * columns + column,
                Rect(input_x, input_y, input_right - input_x, input_bottom - input_y),
                core,
            )
            region.input_rect.validate(frame_width, frame_height)
            region.core_rect.validate(frame_width, frame_height)

            if input_x % alignment or input_y % alignment:
                raise ValueError(
                    f"Fixed-grid input origin is not aligned to {alignment}: {region.input_rect}"
                )

            if not (
                input_x <= core.x
                and input_y <= core.y
                and input_right >= core.x + core.width
                and input_bottom >= core.y + core.height
            ):
                raise ValueError(f"Fixed-grid input does not contain its core: {region}")

            full_grid.append(region)

    validate_regions(full_grid, frame_width, frame_height, alignment=1)

    original_support_pixels = sum(region.core_pixels for region in original_regions)
    overlap_by_id = {}

    for candidate in full_grid:
        overlap = 0
        core = candidate.core_rect
        for original in original_regions:
            other = original.core_rect
            overlap_width = max(
                0,
                min(core.x + core.width, other.x + other.width) - max(core.x, other.x),
            )
            overlap_height = max(
                0,
                min(core.y + core.height, other.y + other.height) - max(core.y, other.y),
            )
            overlap += overlap_width * overlap_height

        overlap_by_id[candidate.region_id] = overlap

    ordered = sorted(
        full_grid,
        key=lambda region: (
            -overlap_by_id[region.region_id],
            region.core_rect.y,
            region.core_rect.x,
            region.region_id,
        ),
    )
    areas = [region.core_pixels for region in ordered]
    prefix_areas = [0]

    for area in areas:
        prefix_areas.append(prefix_areas[-1] + area)

    def closest_prefix(target_pixels: int, minimum_count: int = 1) -> int:
        candidates = range(minimum_count, len(prefix_areas))
        return min(candidates, key=lambda count: (abs(prefix_areas[count] - target_pixels), count))

    original_count = closest_prefix(original_support_pixels)
    target_pixels = int(round(target_fraction * frame_width * frame_height))
    target_count = closest_prefix(target_pixels, minimum_count=original_count)

    if target_count <= original_count:
        target_count = min(original_count + 1, len(ordered))

    return {
        "original": ordered[:original_count],
        "target_50": ordered[:target_count],
        "full_grid": ordered,
    }


def patch_region(image, region: Region, crop_output):
    """Copy only the output core from an actual regional RUN into a cache image."""
    core, inp = region.core_rect, region.input_rect

    if crop_output.ndim != image.ndim or crop_output.shape[:2] != (inp.height, inp.width):
        raise ValueError(
            f"Regional output shape {crop_output.shape} does not match input crop {inp}"
        )

    if crop_output.shape[2:] != image.shape[2:]:
        raise ValueError(
            f"Regional output channels {crop_output.shape[2:]} do not match cache {image.shape[2:]}"
        )

    src_x, src_y = core.x - inp.x, core.y - inp.y
    image[core.y:core.y + core.height, core.x:core.x + core.width, ...] = crop_output[
        src_y:src_y + core.height,
        src_x:src_x + core.width,
        ...,
    ]

    return image


def region_from_crop(
    region_id: int,
    crop: Rect,
    halo: int,
    frame_width: int,
    frame_height: int,
) -> Region:
    crop.validate(frame_width, frame_height)
    if halo < 0 or 2 * halo >= min(crop.width, crop.height):
        raise ValueError(f"Halo {halo} leaves no core in {crop}")

    core = Rect(crop.x + halo, crop.y + halo, crop.width - 2 * halo, crop.height - 2 * halo)
    core.validate(frame_width, frame_height)
    return Region(region_id=region_id, input_rect=crop, core_rect=core)


def validate_regions(
    regions: list[Region],
    frame_width: int,
    frame_height: int,
    alignment: int,
    require_disjoint_cores: bool = True,
) -> None:
    """Check frame bounds, crop alignment, core containment, and core overlap.

    Input crops may overlap because only output cores are stitched into the frame.
    ``require_disjoint_cores`` protects that composition invariant when callers
    construct a candidate set for concurrent regional updates.
    """
    if alignment <= 0:
        raise ValueError("alignment must be positive")

    seen: set[int] = set()

    for region in regions:
        if region.region_id in seen:
            raise ValueError(f"Duplicate region id {region.region_id}")

        seen.add(region.region_id)
        region.input_rect.validate(frame_width, frame_height)
        region.core_rect.validate(frame_width, frame_height)

        if any(
            value % alignment
            for value in (
                    region.input_rect.x,
                    region.input_rect.y,
                    region.input_rect.width,
                    region.input_rect.height,
            )
        ):
            raise ValueError(f"OIDN crop must align to {alignment}: {region.input_rect}")

        if not (
            region.input_rect.x <= region.core_rect.x
            and region.input_rect.y <= region.core_rect.y
            and region.core_rect.x + region.core_rect.width
            <= region.input_rect.x + region.input_rect.width
            and region.core_rect.y + region.core_rect.height
            <= region.input_rect.y + region.input_rect.height
        ):
            raise ValueError(f"Core is not inside its input crop: {region}")

    if require_disjoint_cores:
        for i, a in enumerate(regions):
            for b in regions[i + 1:]:
                overlap_x = max(a.core_rect.x, b.core_rect.x) < min(
                    a.core_rect.x + a.core_rect.width,
                    b.core_rect.x + b.core_rect.width,
                )
                overlap_y = max(a.core_rect.y, b.core_rect.y) < min(
                    a.core_rect.y + a.core_rect.height,
                    b.core_rect.y + b.core_rect.height,
                )

                if overlap_x and overlap_y:
                    raise ValueError(f"Region output cores overlap: {a.region_id}, {b.region_id}")
