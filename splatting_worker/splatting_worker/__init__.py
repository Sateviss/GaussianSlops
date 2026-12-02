"""Worker side of the Splatting add-on.

Blender spawns `python -m splatting_worker <job.json>` per bake. The job file names the node type, its
settings and its input handles; the worker writes its outputs, `progress.json` and `result.json` into the
job's output folder. See BLENDER_PLAN.md §2–3.
"""

__version__ = "0.1.0"

# Bumped when the job/result file format changes; the add-on refuses workers with another protocol.
PROTOCOL = 1
