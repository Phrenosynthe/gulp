# gulp_swallow_bolus.py -- Claude. Part 2 of the classic swallow, the bolus: whatever the character swallows (food, a small animal, a figure)
# as a soft body: a coarse cage of it (decimated, kept closed) with Cloth: low bending so it folds, internal springs and a little pressure so
# it keeps its volume, self collision so a folded body doesn't pass through itself; colliding with the tract (gulp_swallow_tract: the
# mouth, pharynx, esophagus), the gate (closed until the swallow) and the teeth. The cage is pulled toward its own animated shape by a goal
# (pin) that is weak inside the mouth, so the walls, not the animation, decide where it goes; the full-res object follows the cage
# (Surface Deform). The guide (where the animation pulls it): its own keys up to the lips, then guide_path() along the tract's centre.
#   import gulp_swallow_bolus as SB; cage = SB.make(obj, colliders, sc, f0, f1, ...)
import bpy, math
import numpy as np
def make(obj, colliders, sc, f0, f1, ratio=0.06, pin=0.25, pin_group=None, bend=0.05, tension=4.0, pressure=0.6, quality=10, mass=0.02,
         self_coll=True, dist=0.0015, name=None, follow=True, say=print):
    """obj: the bolus's full-res mesh (its own modifiers/rig as animated). Returns the cage."""
    name = name or (obj.name + '_SWALLOW_cage')
    cage = obj.copy(); cage.data = obj.data.copy(); cage.name = name; sc.collection.objects.link(cage)
    cage.animation_data_clear()                                                    # (not its source's keys: they showed it in renders)
    if cage.data.shape_keys: cage.shape_key_clear()
    for m in list(cage.modifiers):
        if m.type not in ('ARMATURE',): cage.modifiers.remove(m)
    dm = cage.modifiers.new('decimate', 'DECIMATE'); dm.ratio = ratio
    with bpy.context.temp_override(object=cage, active_object=cage, selected_objects=[cage]):
        bpy.ops.object.modifier_move_to_index(modifier=dm.name, index=0)      # first: only the rest mesh is decimated (not a posed one)
        bpy.ops.object.modifier_apply(modifier=dm.name)
    vg = cage.vertex_groups.get('SW_pin') or cage.vertex_groups.new(name='SW_pin')
    W = np.full(len(cage.data.vertices), pin, float)
    if pin_group is not None:                                                       # e.g. an end held in the fingers: pinned hard
        for i, w in pin_group(cage).items(): W[i] = max(W[i], w)
    for i, w in enumerate(W): vg.add([i], float(w), 'REPLACE')
    cl = cage.modifiers.new('Cloth', 'CLOTH'); s = cl.settings; c = cl.collision_settings
    s.quality = quality; s.mass = mass; s.tension_stiffness = s.compression_stiffness = tension; s.shear_stiffness = tension * 0.5
    s.bending_stiffness = bend; s.tension_damping = s.compression_damping = 5.0; s.air_damping = 1.0
    s.vertex_group_mass = 'SW_pin'; s.pin_stiffness = 1.0
    try:
        s.use_pressure = True; s.uniform_pressure_force = pressure; s.use_internal_springs = True; s.internal_spring_max_length = 0.0
        s.internal_tension_stiffness = tension * 0.5; s.internal_compression_stiffness = tension * 0.5
    except Exception as e: say('[bolus] pressure/internal springs not set', e)
    s.effector_weights.gravity = 0.3
    c.use_collision = True; c.distance_min = dist; c.collision_quality = 4; c.use_self_collision = self_coll; c.self_distance_min = dist * 0.8
    c.impulse_clamp = 0.02
    cl.point_cache.frame_start = f0; cl.point_cache.frame_end = f1
    coll = bpy.data.collections.new(name + '_colliders'); sc.collection.children.link(coll)
    for o in colliders:
        if o is not None and o.name not in coll.objects: coll.objects.link(o)
    c.collection = coll
    if follow:                                                                       # the full-res bolus rides the cage from f0
        sd = obj.modifiers.new('SWALLOW_follow', 'SURFACE_DEFORM'); sd.target = cage; sd.falloff = 8.0
        sc.frame_set(f0)
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.surfacedeform_bind(modifier=sd.name)
    cage.hide_render = True; cage.display_type = 'WIRE'
    say('[bolus]', name, len(cage.data.vertices), 'verts; colliders', [o.name for o in colliders if o is not None])
    return cage
def guide_path(rig_or_obj, keys, frames, rot=None):
    """Key an object's (or a rig's) location along world points (keys) at frames; LINEAR between. rot: optional euler per key."""
    for i, (p, f) in enumerate(zip(keys, frames)):
        rig_or_obj.location = p; rig_or_obj.keyframe_insert('location', frame=f)
        if rot is not None: rig_or_obj.rotation_euler = rot[i]; rig_or_obj.keyframe_insert('rotation_euler', frame=f)
def hide_after(objs, frame):
    for o in objs:
        for f, h in ((frame - 1, False), (frame, True)): o.hide_render = h; o.keyframe_insert('hide_render', frame=f); o.hide_viewport = h; o.keyframe_insert('hide_viewport', frame=f)
# ---------------------------------------------------------------- the rail: the bolus carried along a path, bending with it
# (first tests: one guide bone carried it straight, and its tail and head went through the curved tract walls; a chain of bones each set
# along the path at its own arc length makes it follow the bend like a train on a track; the soft body then only squashes and folds)
def rail_weights(obj, a, c, t0, t1, nb, M=None):
    """Vertex groups R0..R(nb-1) on obj, blended along axis a (unit, head end positive; world if M given else local) between t0 and t1."""
    V = np.array([v.co[:] for v in obj.data.vertices])
    if M is not None: V = V @ np.array(M)[:3, :3].T + np.array(M)[:3, 3]
    t = (V - c) @ a; L = t1 - t0
    u = (t1 - t) / L * nb - 0.5                                               # position in bone units from the head (bone centres at 0..nb-1)
    for i in range(nb):
        w = np.clip(1.0 - np.abs(u - i), 0.0, 1.0)
        if i == 0: w = np.where(u < 0, 1.0, w)
        if i == nb - 1: w = np.where(u > nb - 1, 1.0, w)
        vg = obj.vertex_groups.get('R%d' % i) or obj.vertex_groups.new(name='R%d' % i)
        for j in np.nonzero(w > 1e-4)[0]: vg.add([int(j)], float(w[j]), 'REPLACE')
def rail_rig(sc, obj, axis_local, nb=6, name=None, also=()):
    """A chain of nb bones along obj's long axis (local unit vector, head end positive); obj (and the objects in also, same space) get
    vertex groups R0..R(nb-1) blended along the axis and an Armature modifier on it. Returns (rig, length, nb)."""
    import bpy
    name = name or (obj.name + '_SWALLOW_rail')
    V = np.array([v.co[:] for v in obj.data.vertices]); a = np.array(axis_local, float); a /= np.linalg.norm(a)
    c = V.mean(0); t = (V - c) @ a; t0, t1 = float(t.min()), float(t.max()); L = t1 - t0
    arm = bpy.data.armatures.new(name); R = bpy.data.objects.new(name, arm); sc.collection.objects.link(R); R.matrix_world = obj.matrix_world.copy()
    vl = bpy.context.view_layer; vl.objects.active = R
    bpy.ops.object.mode_set(mode='EDIT')
    for i in range(nb):                                                     # R0 at the head end
        e = arm.edit_bones.new('R%d' % i); h = c + a * (t1 - L * i / nb); tl = c + a * (t1 - L * (i + 1) / nb)
        e.head = tuple(h); e.tail = tuple(tl)
    bpy.ops.object.mode_set(mode='OBJECT')
    for o in (obj,) + tuple(also):
        rail_weights(o, a, c, t0, t1, nb)
        am = o.modifiers.new('SWALLOW_rail', 'ARMATURE'); am.object = R
    return R, L, nb
def _along(Pts, s):
    """Point and tangent at arc length s along a polyline (extrapolated straight past both ends)."""
    d = np.linalg.norm(np.diff(Pts, axis=0), axis=1); cs = np.concatenate([[0], np.cumsum(d)])
    if s <= 0: t = (Pts[1] - Pts[0]) / d[0]; return Pts[0] + t * s, t
    if s >= cs[-1]: t = (Pts[-1] - Pts[-2]) / d[-1]; return Pts[-1] + t * (s - cs[-1]), t
    i = int(np.searchsorted(cs, s) - 1); u = (s - cs[i]) / d[i]; t = (Pts[i + 1] - Pts[i]) / d[i]; return Pts[i] + (Pts[i + 1] - Pts[i]) * u, t
def key_rail(R, L, nb, frame, Pts, s_head, squeeze=1.0, up_hint=(0, 0, 1), radial=None, side=None, theta=None, ret_theta=False):
    """Set the chain so bone i spans its share of arc length behind s_head along Pts (world; the path's start is the outside, its end
    deep), keyed at frame. squeeze: < 1 packs it shorter (a number, or one per bone: e.g. the body packed, the tail not).
    side: a world vector across the character (left-right): each bone's roll taken from it (stable on any path, unlike a fixed up), turned by
    theta[i] (the bone's own roll at the switch, so the switch doesn't spin it); ret_theta: return those angles (from the rest) instead."""
    from mathutils import Matrix, Vector
    Mi = R.matrix_world.inverted(); sq = list(squeeze) if hasattr(squeeze, '__len__') else [squeeze] * nb
    segs = [L / nb * q for q in sq]; th_out = []; s_ = s_head
    for i in range(nb):
        seg = segs[i]; h, _ = _along(Pts, s_); tl, _ = _along(Pts, s_ - seg); s_ -= seg
        y = Vector((tl - h).tolist()); y.normalize()                              # bone y: from its head toward its tail (toward the bolus's tail)
        if side is not None:
            x = Vector(side) - y * Vector(side).dot(y)
            if x.length < 1e-6: x = y.orthogonal()
            x.normalize()
            if ret_theta:                                                           # the rest bone's x (world) against this x, about y
                xr = (R.matrix_world.to_3x3() @ R.pose.bones['R%d' % i].bone.matrix_local.to_3x3()).col[0]
                xr = xr - y * xr.dot(y); xr.normalize(); th_out.append(math.atan2(x.cross(xr).dot(y), x.dot(xr)))
            if theta is not None:
                from mathutils import Quaternion
                x = Quaternion(y, theta[i]) @ x
        else:
            x = Vector(up_hint).cross(y)
            if x.length < 1e-6: x = Vector((1, 0, 0))
            x.normalize()
        z = x.cross(y)
        M = Matrix((x, y, z)).transposed().to_4x4(); M.translation = Vector(h.tolist())
        pb = R.pose.bones['R%d' % i]; pb.rotation_mode = 'QUATERNION'
        lenr = (pb.bone.tail_local - pb.bone.head_local).length
        k = 1.0 if radial is None else float(radial(s_ + seg * 0.5))                # the cross-section squeezed to the passage (peristalsis)
        pb.matrix = Mi @ M; pb.scale = (k, max(0.2, (seg / lenr)), k)
        bpy_update()
        pb.keyframe_insert('location', frame=frame); pb.keyframe_insert('rotation_quaternion', frame=frame); pb.keyframe_insert('scale', frame=frame)
    return th_out if ret_theta else None
def bpy_update():
    import bpy
    bpy.context.view_layer.update()
