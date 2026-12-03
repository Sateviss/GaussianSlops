from . import cameras, curves, frames, inputs, points, sfm, utility, vectors, viewer

CLASSES = [*inputs.CLASSES, *frames.CLASSES, *sfm.CLASSES, *cameras.CLASSES, *points.CLASSES, *utility.CLASSES, *curves.CLASSES, *vectors.CLASSES, *viewer.CLASSES]

# Create every parameter's value socket class now, so registration includes them.
for _cls in CLASSES:
    if hasattr(_cls, "param_idnames"):
        _cls.param_idnames()
