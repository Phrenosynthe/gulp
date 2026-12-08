"""gulp_common.py -- small helpers shared by the Gulp modules (editor's pass, Dec 6 2026).

Importing it puts the Gulp folder on sys.path, which every module that pushes skin needs. Nothing here builds anything by itself.
"""
import os
import sys
import math
import bpy

_THIS = os.path.dirname(os.path.abspath(__file__))
for _p in (_THIS,):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def smoothstep(x):
    """Clamped 0..1 smoothstep."""
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


def gauss(x, mu, sig):
    return math.exp(-0.5 * ((float(x) - float(mu)) / max(float(sig), 1e-6)) ** 2)


def value_clock(name, sockets):
    """A shader node group whose outputs are plain Value nodes, used as a clock that scripts set per frame.
    sockets: [(socket name, value node name, default), ...]. Rebuilt in place if it exists (same name, same nodes)."""
    ng = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, 'ShaderNodeTree')
    ng.nodes.clear(); ng.interface.clear()
    out = ng.nodes.new('NodeGroupOutput')
    for sname, vname, dfl in sockets:
        ng.interface.new_socket(sname, in_out='OUTPUT', socket_type='NodeSocketFloat')
        v = ng.nodes.new('ShaderNodeValue'); v.name = vname; v.outputs[0].default_value = float(dfl)
        ng.links.new(v.outputs[0], out.inputs[sname])
    return ng


def bake_cloth(handle, sc=None):
    """Free and re-bake the cloth point cache of a Gulp handle (handle['cloth'] is the Cloth modifier)."""
    sc = sc or bpy.context.scene
    cm = handle['cloth']
    with bpy.context.temp_override(scene=sc, point_cache=cm.point_cache):
        bpy.ops.ptcache.free_bake()
    sc.frame_set(cm.point_cache.frame_start)
    with bpy.context.temp_override(scene=sc, point_cache=cm.point_cache):
        bpy.ops.ptcache.bake(bake=True)


# The esophagus bolus schedule's default timings (seconds), shared with the cycle timeline so the two agree.
ESO_HANG_S = 1.0       # waiting at the back of the mouth / top of the pharynx before the swallow reflex
ESO_PHARYNX_S = 0.6    # the reflex: pharynx to the upper esophageal sphincter
ESO_TRANSIT_S = 4.5    # down the esophagus and through the cardia


from mathutils import Matrix, Vector


def find_rig(body_mesh, rig=None):
    """Return `rig` if given, else the first Armature modifier's target on `body_mesh` (or None)."""
    if rig is not None:
        return rig
    if body_mesh is not None:
        for m in body_mesh.modifiers:
            if m.type == 'ARMATURE' and m.object is not None:
                return m.object
    return None


def rig_to_body_rest_matrix(body_mesh, rig):
    """Transform from `rig` armature-local rest space into `body_mesh` local rest space.
    Invariant to `rig.matrix_world` (translation, rotation, scale) and pose!"""
    if rig is None or body_mesh is None:
        return Matrix.Identity(4)
    try:
        return body_mesh.matrix_world.inverted() @ rig.matrix_world
    except Exception:
        return Matrix.Identity(4)


# Bone names. The modules ask for the Diffeomorphic MHX names; a raw Daz import (DAZ rig, Genesis 9 or 8) has its own. Each name
# also matches its equivalents on the other rigs (MHX, then G9, then G8), so one call works on any of them.
BONE_ALIASES = {
    'spine': ('spine1', 'abdomenLower'), 'spine-1': ('spine2', 'abdomenUpper'), 'chest': ('spine3', 'chestLower'), 'chest-1': ('spine4', 'chestUpper'),
    'spine3(drv)': ('spine3', 'chestLower'), 'spine4(drv)': ('spine4', 'chestUpper'), 'neck': ('neck1', 'neckLower'), 'neck-1': ('neck2', 'neckUpper'),
    'clavicle.L': ('l_shoulder', 'lCollar'), 'clavicle.R': ('r_shoulder', 'rCollar'),
    'abdomenLower': ('spine', 'spine1'), 'abdomenUpper': ('spine-1', 'spine2'), 'chestLower': ('chest', 'spine3'), 'chestUpper': ('chest-1', 'spine4'),
    'neckLower': ('neck', 'neck1'), 'neckUpper': ('neck-1', 'neck2')}


def expand_bone_names(names):
    """The names, each followed by its equivalents on the other rig types (BONE_ALIASES), without repeats."""
    out = []
    for n in names:
        for m in (n,) + BONE_ALIASES.get(n, ()):
            if m not in out:
                out.append(m)
    return out


def find_bone_name(rig, names):
    """The first of `names` (or an equivalent) that the rig has, or None."""
    if rig is None or rig.type != 'ARMATURE':
        return None
    for n in expand_bone_names(names):
        if n in rig.data.bones:
            return n
    return None


def rest_bone_head_in_body(body_mesh, rig, bone_names, fallback):
    """Return rest-pose bone head in `body_mesh` local rest space for the first matching bone name."""
    if rig is not None and rig.data is not None:
        r2b = rig_to_body_rest_matrix(body_mesh, rig)
        for bn in expand_bone_names(bone_names):
            b = rig.data.bones.get(bn)
            if b is not None:
                return r2b @ b.head_local
    return Vector(fallback)


def rest_bone_tail_in_body(body_mesh, rig, bone_names, fallback):
    """Return rest-pose bone tail in `body_mesh` local rest space for the first matching bone name."""
    if rig is not None and rig.data is not None:
        r2b = rig_to_body_rest_matrix(body_mesh, rig)
        for bn in expand_bone_names(bone_names):
            b = rig.data.bones.get(bn)
            if b is not None:
                return r2b @ b.tail_local
    return Vector(fallback)


def posed_bone_frame_world(rig, bone_names):
    """Return the world transform carrying a point from `rig` rest space to its current posed world
    position via the first matching bone: `M_world = rig.matrix_world @ pb.matrix @ b.matrix_local^-1`."""
    if rig is None:
        return Matrix.Identity(4)
    for bn in expand_bone_names(bone_names):
        pb = rig.pose.bones.get(bn)
        if pb is not None:
            return rig.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted()
    return rig.matrix_world.copy()


def ensure_bone_frame_empty(rig, bone_names, name, sc=None):
    """Create/update a tiny invisible Empty bone-parented to the first matching bone such that
    `empty.matrix_world == posed_bone_frame_world(rig, bone_names)` on EVERY frame automatically."""
    sc = sc or bpy.context.scene
    bn = None
    if rig is not None:
        for cand in expand_bone_names(bone_names):
            if cand in rig.data.bones:
                bn = cand
                break
    emp = bpy.data.objects.get(name)
    if emp is None:
        emp = bpy.data.objects.new(name, None)
        emp.empty_display_size = 0.01
        emp.hide_viewport = True
        emp.hide_render = True
        sc.collection.objects.link(emp)
    if rig is not None and bn is not None:
        emp.parent = rig
        emp.parent_type = 'BONE'
        emp.parent_bone = bn
        # With Blender bone parenting, child.matrix_world = rig.mw @ pb.matrix @ T(0,len,0) @ mpi @ local.
        # Setting `matrix_parent_inverse = (pb.bone.matrix_local @ T(0,len,0)).inverted()` makes
        # `emp.matrix_world == rig.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted()`!
        b = rig.data.bones[bn]
        t_tail = Matrix.Translation((0.0, float(b.length), 0.0))
        emp.matrix_parent_inverse = (b.matrix_local @ t_tail).inverted()
        emp.matrix_basis = Matrix.Identity(4)
    elif rig is not None:
        emp.parent = rig
        emp.parent_type = 'OBJECT'
        emp.matrix_parent_inverse = Matrix.Identity(4)
        emp.matrix_basis = Matrix.Identity(4)
    return emp


def move_before_armature(body_mesh, mod_names):
    """Place one or more modifiers (in order) strictly BEFORE the first ARMATURE modifier (or before
    SUBSURF if unrigged), so rest-space skin deformations ride automatically with every rig pose,
    translation, rotation, and scale!"""
    if isinstance(mod_names, str):
        mod_names = [mod_names]
    arm_idx = next((i for i, m in enumerate(body_mesh.modifiers) if m.type == 'ARMATURE'), None)
    if arm_idx is None:
        arm_idx = next((i for i, m in enumerate(body_mesh.modifiers) if m.type == 'SUBSURF'), len(body_mesh.modifiers))
    # Compute target insertion index counting only modifiers outside `mod_names`
    target_idx = sum(1 for m in list(body_mesh.modifiers)[:arm_idx] if m.name not in mod_names)
    with bpy.context.temp_override(object=body_mesh, active_object=body_mesh):
        for offset, mn in enumerate(mod_names):
            if mn in body_mesh.modifiers:
                bpy.ops.object.modifier_move_to_index(modifier=mn, index=target_idx + offset)


def require_mask(n, what, body_name):
    """Fail loudly if a skin coupling finds 0 vertices in its anatomical mask."""
    if n == 0:
        raise RuntimeError(f'[gulp] {what} on {body_name}: 0 vertices in its rest-space mask.')


def keep_clothes_outside(body_mesh, clothes=None, offset=0.0015, name='GULP_KeepOutside'):
    """The skin couplings (neck bulge, belly, lower belly, chest thump, burp) move the body's skin; garments are separate meshes that only
    follow the armature, so a big swell comes through them. This keeps each garment outside the body: a Shrinkwrap (Outside Surface) on the
    body right after the garment's Armature modifier, so only cloth the swollen skin would pass through moves. clothes=None: every mesh on
    the same rig except eyes, mouth, lashes, brows, hair and beard. Returns the names of the garments it set up."""
    rig = find_rig(body_mesh)
    if clothes is None:
        skip = ('eye', 'mouth', 'tear', 'lash', 'brow', 'hair', 'beard', 'teeth', 'tongue', 'gulp')
        clothes = [o for o in bpy.data.objects if o.type == 'MESH' and o is not body_mesh and rig is not None and find_rig(o) is rig
                   and not any(k in o.name.lower() for k in skip)]
    done = []
    for ob in clothes:
        m = ob.modifiers.get(name) or ob.modifiers.new(name, 'SHRINKWRAP')
        m.target = body_mesh; m.wrap_method = 'NEAREST_SURFACEPOINT'; m.wrap_mode = 'OUTSIDE_SURFACE'; m.offset = float(offset)
        arm = [i for i, x in enumerate(ob.modifiers) if x.type == 'ARMATURE']
        to = (arm[-1] + 1) if arm else 0
        frm = list(ob.modifiers).index(m)
        if frm != to:
            ob.modifiers.move(frm, to if to < frm else to - 1)
        done.append(ob.name)
    return done
