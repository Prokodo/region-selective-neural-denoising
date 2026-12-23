import numpy as np

from ..data.geometry import Rect, Region


def crop_region_arrays(
    arrays: dict[str, np.ndarray],
    rect: Rect,
) -> dict[str, np.ndarray]:
    return {
        name: value[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width]
        for name, value in arrays.items()
    }


def output_core(output: np.ndarray, region: Region) -> np.ndarray:
    core, input_rect = region.core_rect, region.input_rect
    x, y = core.x - input_rect.x, core.y - input_rect.y
    return output[y:y + core.height, x:x + core.width]
