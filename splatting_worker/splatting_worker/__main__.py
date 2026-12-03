"""python -m splatting_worker <job.json>   run one bake
python -m splatting_worker --check [--colmap PATH] [--ffmpeg PATH] [--ffprobe PATH]   report the environment as JSON
python -m splatting_worker --plot <spec.json>   draw an Array for the Viewer node (see plots.py)
"""

import sys


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--check":
        from .check import main as check_main

        return check_main(argv[1:])
    if len(argv) == 2 and argv[0] == "--plot":
        from .plots import main as plot_main

        return plot_main(argv[1])
    if len(argv) != 1 or argv[0].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    from .runtime import run_job

    return run_job(argv[0])


if __name__ == "__main__":
    sys.exit(main())
