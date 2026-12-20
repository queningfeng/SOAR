"""The spatial field and molecular codec."""

from torch.nn import functional as F

from shared.dynamics import PatchField
from shared.molecular_encoder import ModuleCodec
from shared.radius_graph import DEFAULT_RADIUS_UM


class SpatialField(PatchField):
    def __init__(self, radius=DEFAULT_RADIUS_UM):
        super().__init__(temporal=False, image_width=1024, radius=radius)


class SpatialCodec(ModuleCodec):
    def __init__(self, types, assignment):
        super().__init__(len(assignment), types, assignment, temporal=False)


def sample_histology(features, support, rc, origin_rc, span_rc):
    """Bilinear lookup on one frozen H&E grid. Coordinates follow row-column order."""
    normalized = (rc - origin_rc) / span_rc * 2 - 1
    grid = normalized.flip(-1).reshape(1, len(rc), 1, 2)

    def sample(values):
        return F.grid_sample(values[None], grid, align_corners=True)[0, :, :, 0].T

    return sample(features), sample(support)[:, 0].clamp(0, 1) >= 0.02
