"""Link this checkout's add-on into Blender and enable it (development install).

    blender -b --python tools/dev_install.py            # link + enable + save preferences
    blender -b --python tools/dev_install.py -- --remove

Creates <user_default extensions repo>/splatting → <repo>/splatting_blender as a directory junction
(Windows, no admin rights needed) or a symlink, so edits in the checkout are live after a Blender restart.
"""

import os
import subprocess
import sys
from pathlib import Path

import addon_utils
import bpy

MODULE = "bl_ext.user_default.splatting"
src = Path(__file__).resolve().parents[1] / "splatting_blender"
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if bpy.app.factory_startup:  # it saves the preferences: factory ones would replace the user's
    sys.exit("run without --factory-startup: this script saves the Blender preferences")

repo = next((r for r in bpy.context.preferences.extensions.repos if r.module == "user_default"), None)
if repo is None:
    sys.exit("Blender has no 'user_default' extensions repository")
repo_dir = Path(repo.directory)
repo_dir.mkdir(parents=True, exist_ok=True)
link = repo_dir / "splatting"

if "--remove" in args:
    addon_utils.disable(MODULE, default_set=True)
    if link.exists() or link.is_symlink():
        os.rmdir(link) if sys.platform == "win32" else link.unlink()
    bpy.ops.wm.save_userpref()
    print("Removed", link)
    sys.exit(0)

if link.exists() or link.is_symlink():
    if Path(os.path.realpath(link)) != src:
        sys.exit(f"{link} exists and is not a link to {src}: remove it first")
else:
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(src)], check=True, capture_output=True)
    else:
        link.symlink_to(src, target_is_directory=True)
    print("Linked", link, "→", src)

bpy.ops.extensions.repo_refresh_all()
addon_utils.enable(MODULE, default_set=True, handle_error=None)
bpy.ops.wm.save_userpref()
print("Enabled", MODULE, "loaded:", MODULE in bpy.context.preferences.addons)
