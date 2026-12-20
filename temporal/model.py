"""The temporal field and molecular codec."""

from shared.dynamics import PatchField
from shared.molecular_encoder import ModuleCodec
from shared.radius_graph import DEFAULT_RADIUS_UM


class TemporalField(PatchField):
    def __init__(self, radius=DEFAULT_RADIUS_UM):
        super().__init__(temporal=True, image_width=384, radius=radius)


class TemporalCodec(ModuleCodec):
    def __init__(self, types, assignment):
        super().__init__(len(assignment), types, assignment, temporal=True)
