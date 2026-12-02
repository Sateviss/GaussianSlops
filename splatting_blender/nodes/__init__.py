from . import frames, inputs, utility, viewer

CLASSES = [*inputs.CLASSES, *frames.CLASSES, *utility.CLASSES, *viewer.CLASSES]

# Create every parameter's value socket class now, so registration includes them.
for _cls in CLASSES:
    if hasattr(_cls, "param_idnames"):
        _cls.param_idnames()
