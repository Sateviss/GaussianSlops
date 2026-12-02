from ..sockets import value_socket
from . import frames, inputs, utility, viewer

CLASSES = [*inputs.CLASSES, *frames.CLASSES, *utility.CLASSES, *viewer.CLASSES]

# Create every parameter's value socket class now, so registration includes them.
for _cls in CLASSES:
    for _ident, _label, _kind, _opts in getattr(_cls, "params_def", ()):
        value_socket(_kind, **_opts)
