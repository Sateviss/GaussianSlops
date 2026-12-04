from . import cameras, choices, curves, depth, environment, frames, inputs, join, points, sfm, splats, utility, vectors, viewer

CLASSES = [*inputs.CLASSES, *frames.CLASSES, *sfm.CLASSES, *cameras.CLASSES, *points.CLASSES, *depth.CLASSES, *splats.CLASSES, *environment.CLASSES, *utility.CLASSES, *curves.CLASSES, *vectors.CLASSES, *viewer.CLASSES, *choices.CLASSES, *join.CLASSES]

# Create every parameter's value socket class now, so registration includes them.
for _cls in CLASSES:
    if hasattr(_cls, "param_idnames"):
        _cls.param_idnames()
