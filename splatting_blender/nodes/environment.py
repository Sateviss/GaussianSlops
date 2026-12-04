"""Environment from Splats (BLENDER_PLAN.md §7 Splats): a 360° panorama of the splats around an Empty, as the
World's lighting for meshes placed in the splat scene (EEVEE's light probes don't capture Blender's Gaussian
splats)."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from .. import engine
from ..core import coords as CO
from ..engine import NodeError
from .base import SplattingNode, on_change

WORLD_NODE = "Splats Environment"  # the Environment Texture node Use as World adds to the World


class SplattingEnvironmentFromSplatsNode(SplattingNode, bpy.types.Node):
    """A 360° picture of the splats seen from an Empty (gsplat, six 90° views joined), as lighting for a mesh you
    place in the scene: Use as World makes it the World, so the mesh reflects the room and is lit in its colours.
    Lamps and windows were clipped in the photos, so their light is too weak: raise Highlight Boost"""

    bl_idname = "SplattingEnvironmentFromSplatsNode"
    bl_label = "Environment from Splats"
    bl_icon = "WORLD"

    node_type = "environment_from_splats"
    node_version = 1
    gpu = True
    inputs_def = (("splats", "Splats", "splats", False),)
    input_tips = {"splats": "The trained splats (shown where a Viewer shows them)"}
    params_def = (
        ("width", "Width", "int",
         dict(default=2048, min=256, soft_max=8192, step=256,
              description="Panorama width in pixels (height = half). 2048 is plenty for lighting; more for sharp "
                          "reflections")),
        ("near", "Near Clip", "float",
         dict(default=0.1, min=0.0, soft_max=1.0, precision=3, step=1, subtype="DISTANCE", unit="LENGTH",
              description="Gaussians nearer to the Empty than this are left out, in scene units: the spot where "
                          "the object stands, and floaters around it")),
        ("highlight_boost", "Highlight Boost", "float",
         dict(default=1.0, min=1.0, soft_max=20.0, precision=1,
              description="Near-white pixels (lamps, windows) are made up to this many times brighter, smoothly "
                          "from 85 % white. The photos clipped them, so 1 (off) lights the object too weakly; it is "
                          "a guess, set it by eye")),
    )
    outputs_def = (("environment", "Environment", "environment"),)
    output_tips = {"environment": "The panorama (environment.hdr in the bake): Blender's equirectangular layout in "
                                  "world axes"}
    required_inputs = ("splats",)

    target: bpy.props.PointerProperty(
        type=bpy.types.Object, name="Empty", update=on_change,
        description="Where the inserted object stands: the panorama is seen from its origin (its rotation and "
                    "scale don't matter). Moving it asks for a new bake")
    strength: bpy.props.FloatProperty(
        name="Strength", default=1.0, min=0.0, soft_max=10.0, update=lambda self, ctx: self.apply_strength(),
        description="The World's strength when Use as World set it up (never changes the bake)")

    def hashed_settings(self, values):
        out = super().hashed_settings(values)
        out["empty"] = (np.round(np.asarray(self.target.matrix_world.translation), 3).tolist()
                        if self.target else None)
        return out

    def preview(self, inputs, values):
        if self.target is None:
            raise NodeError("pick the Empty where the object stands")
        return {"from": self.target.name}

    def job_plan(self, inputs, values):
        """The Empty's position and the world axes in the splats' model coordinates (what gsplat renders in)."""
        s = self.hashed_settings(values)
        if s["empty"] is None:
            raise NodeError("pick the Empty where the object stands")
        disp = CO.display(inputs["splats"])  # model → Blender world (a similarity)
        scale = CO.scale_of(disp)
        R = disp[:3, :3] / scale
        centre = np.linalg.inv(disp) @ np.r_[s["empty"], 1.0]
        return {"centre": centre[:3].tolist(), "world_to_model": R.T.tolist(), "near": float(s["near"]) / scale,
                "world_position": s["empty"]}

    def apply_strength(self):
        world = bpy.context.scene.world if bpy.context.scene else None
        if world and world.use_nodes and world.node_tree.nodes.get(WORLD_NODE):
            bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
            if bg is not None:
                bg.inputs["Strength"].default_value = self.strength

    def draw_settings(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "target")
        row.operator("splatting.environment_place_empty", text="", icon="EMPTY_AXIS").node_name = self.name
        col = layout.column(align=True)
        col.operator("splatting.environment_use_as_world", icon="WORLD").node_name = self.name
        col.prop(self, "strength")


def _hdr_of(node) -> Path | None:
    r = engine.results(node.id_data).get(node.name)
    h = (r.outputs or {}).get("environment") if r and r.state == "baked" else None
    if not h:
        return None
    p = Path(h.get("bake_dir") or "") / h["file"]
    return p if p.is_file() else None


class SPLATTING_OT_environment_use_as_world(bpy.types.Operator):
    """Make the baked panorama the scene's World (Environment Texture → Background): meshes are lit by the splat
    room and reflect it. The splats themselves don't change"""

    bl_idname = "splatting.environment_use_as_world"
    bl_label = "Use as World"
    bl_options = {"REGISTER", "UNDO"}
    node_name: bpy.props.StringProperty()

    def execute(self, context):
        node = next((n for t in engine.splatting_trees() for n in t.nodes if n.name == self.node_name), None)
        path = _hdr_of(node) if node else None
        if path is None:
            self.report({"WARNING"}, "bake the Environment from Splats node first")
            return {"CANCELLED"}
        scene = context.scene
        world = scene.world or bpy.data.worlds.new("World")
        scene.world = world
        world.use_nodes = True
        nt = world.node_tree
        bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None) or nt.nodes.new("ShaderNodeBackground")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None) or nt.nodes.new("ShaderNodeOutputWorld")
        tex = nt.nodes.get(WORLD_NODE) or nt.nodes.new("ShaderNodeTexEnvironment")
        tex.name = tex.label = WORLD_NODE
        tex.location = (bg.location.x - 300, bg.location.y)
        old = tex.image
        img = bpy.data.images.load(str(path), check_existing=True)
        img.reload()  # same path after a re-bake elsewhere is a different file
        tex.image = img
        if old is not None and old != img and old.users == 0:
            bpy.data.images.remove(old)
        nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
        if not out.inputs["Surface"].links:
            nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        bg.inputs["Strength"].default_value = node.strength
        return {"FINISHED"}


class SPLATTING_OT_environment_place_empty(bpy.types.Operator):
    """Use the active object as this node's Empty, or add a new Empty at the 3D cursor"""

    bl_idname = "splatting.environment_place_empty"
    bl_label = "Place Empty"
    bl_options = {"REGISTER", "UNDO"}
    node_name: bpy.props.StringProperty()

    def execute(self, context):
        node = next((n for t in engine.splatting_trees() for n in t.nodes if n.name == self.node_name), None)
        if node is None:
            return {"CANCELLED"}
        obj = context.active_object
        if obj is None or obj == node.target:
            obj = bpy.data.objects.new(f"{node.name} Empty", None)
            obj.empty_display_type = "SPHERE"
            obj.empty_display_size = 0.1
            obj.location = context.scene.cursor.location
            context.scene.collection.objects.link(obj)
        node.target = obj
        engine.touch()
        return {"FINISHED"}


CLASSES = [SplattingEnvironmentFromSplatsNode, SPLATTING_OT_environment_use_as_world,
           SPLATTING_OT_environment_place_empty]
