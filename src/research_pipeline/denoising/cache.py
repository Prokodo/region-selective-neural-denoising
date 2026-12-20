from dataclasses import dataclass

import numpy as np

from ..data.geometry import Region, patch_region


@dataclass
class RegionalCache:
    image: np.ndarray
    last_refresh: dict[int, int]

    @classmethod
    def initialized(cls, image: np.ndarray, region_ids: list[int], frame_index: int):
        return cls(
            np.array(image, copy=True),
            {int(region_id): int(frame_index) for region_id in region_ids},
        )

    def age(self, region_id: int, frame_index: int) -> int:
        return max(0, int(frame_index) - self.last_refresh[int(region_id)])

    def update(self, region: Region, regional_output: np.ndarray, frame_index: int) -> None:
        patch_region(self.image, region, regional_output)
        self.last_refresh[region.region_id] = int(frame_index)
