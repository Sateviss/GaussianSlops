from ..sockets import legacy_socket
from . import cameras, choices, geonodes, groups, curves, depth, environment, frames, inputs, join, points, sfm, splat_cleanup, splats, utility, vectors, viewer, volumes

CLASSES = [*inputs.CLASSES, *frames.CLASSES, *sfm.CLASSES, *cameras.CLASSES, *points.CLASSES, *depth.CLASSES, *volumes.CLASSES, *splats.CLASSES, *splat_cleanup.CLASSES, *environment.CLASSES, *utility.CLASSES, *curves.CLASSES, *vectors.CLASSES, *viewer.CLASSES, *choices.CLASSES, *join.CLASSES, *groups.CLASSES, *geonodes.CLASSES]

# The add-on's own per-parameter value sockets of saved trees stay readable (sockets.legacy_socket).
for _cls in CLASSES:
    for _ident, _label, _kind, _opts in getattr(_cls, "params_def", ()):
        legacy_socket(_kind, owner=f"{_cls.node_type}_{_ident}", default=_opts.get("default"))
