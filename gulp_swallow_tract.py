# gulp_swallow_tract.py -- Claude. Part 1 of the classic swallow (collision in the mouth, soft cheeks and lips, hard teeth, a block in the
# throat until the swallow, then down the throat and gone), the tract: the G9 heads have a closed mouth bag and no throat, so anything held
# "in the mouth" deeper than the bag comes out through the jaw. This builds an invisible inner tract for a G9 character: the oral cavity
# (behind the front teeth to the back of the bag), the pharynx and the esophagus down to the chest, as one swept tube skinned to the head,
# jaw, neck and chest bones; a gate disc across the top of the pharynx (the throat block) that opens at the swallow; and a copy of the teeth
# as a hard collider. All of it Collision objects for a soft bolus (part 2), hidden in renders. Rest coordinates were measured on a
# reference G9 head and are shifted to the character's own head height (front is -y).
#   import gulp_swallow_tract as ST; T = ST.build(rig, mouth_mesh, sc, name='GULP')   # T: dict(tract=, gate=, teeth=, centre=[...])
#   ST.open_gate(T, frame)                                                             # the swallow
import bpy, math
from mathutils import Vector
from . import gulp_common as GC
REF_HEAD = (0.0055, 1.5111)   # the reference character's rest head bone (y, z) in its armature space: CENTRE was measured on it
# the centreline in the reference rest pose (armature space), with the tube's half-widths (side, up-down) and the bones each ring follows
CENTRE = [  # (y, z), (rx, rz), {bone: weight}
    ((-0.084, 1.506), (0.020, 0.013), {'head': 0.5, 'lowerjaw': 0.5}),     # just behind the front teeth
    ((-0.066, 1.505), (0.025, 0.017), {'head': 0.5, 'lowerjaw': 0.5}),
    ((-0.047, 1.503), (0.026, 0.018), {'head': 0.5, 'lowerjaw': 0.5}),
    ((-0.030, 1.497), (0.022, 0.017), {'head': 0.7, 'lowerjaw': 0.3}),     # the back of the mouth bag
    ((-0.011, 1.490), (0.017, 0.016), {'head': 1.0}),                       # the oropharynx (the gate sits here), deep and high,
    ((0.004, 1.462), (0.015, 0.015), {'head': 0.5, 'neck-1': 0.5}),         # behind the tongue, so the bend clears the skin under the jaw
    ((0.009, 1.425), (0.014, 0.014), {'neck-1': 1.0}),                      # the esophagus mid neck: the
    ((0.012, 1.390), (0.013, 0.013), {'neck-1': 0.4, 'neck': 0.6}),         # neck rings set back toward the middle of the neck, so the lump
    ((0.012, 1.340), (0.013, 0.013), {'neck': 1.0}),                        # is a swell of the whole front, not a sharp bump out of it
    ((0.010, 1.280), (0.013, 0.013), {'neck': 0.4, 'chest-1': 0.6}),
    ((0.006, 1.210), (0.013, 0.013), {'chest-1': 1.0}),                     # behind the sternum: gone from here on
]
GATE_AT = 4
def _frames(C):
    P = [Vector((0.0, y, z)) for (y, z), _, _ in C]; T = []
    for i in range(len(P)):
        a = P[max(i - 1, 0)]; b = P[min(i + 1, len(P) - 1)]; T.append((b - a).normalized())
    return P, T
def build(rig, mouth, sc, name='GULP', seg=16, scale=1.0, throat=1.35, coll_name='SWALLOW_tract', thick=0.003, ofs=None):
    """rig: the character's armature (G9, MHX or DAZ); mouth: its 'Genesis 9 Mouth Mesh' (teeth groups upperteeth/lowerteeth). ofs: (dy, dz) added to
    CENTRE; None (default) takes it from this rig's rest head bone against the reference character's (REF_HEAD). MHX or raw Daz (DAZ) rigs."""
    coll = bpy.data.collections.get(coll_name) or bpy.data.collections.new(coll_name)
    if coll.name not in sc.collection.children: sc.collection.children.link(coll)
    PB = rig.pose.bones; Mr = rig.matrix_world
    if ofs is None:
        hb = rig.data.bones.get(GC.find_bone_name(rig, ('head',)) or 'head')
        ofs = (float(hb.head_local.y) - REF_HEAD[0], float(hb.head_local.z) - REF_HEAD[1]) if hb else (0.0, 0.0)
    def _wd(wd):   # each ring's bones, by this rig's names
        out = {}
        for b, w in wd.items():
            nb = GC.find_bone_name(rig, (b,))
            if nb: out[nb] = out.get(nb, 0.0) + w
        return out
    C = [((y + ofs[0], z + ofs[1]), (rx * scale * (throat if i >= GATE_AT else 1.0), rz * scale * (throat if i >= GATE_AT else 1.0)), _wd(wd))
         for i, ((y, z), (rx, rz), wd) in enumerate(CENTRE)]                    # throat: the pharynx and esophagus stretched for a whole bolus
    P, T = _frames(C); X = Vector((1, 0, 0))
    verts, faces, ringw = [], [], []
    for i, (p, t) in enumerate(zip(P, T)):
        n = X.cross(t).normalized()                                            # the ring's "up" (perpendicular to the path, in the midplane)
        rx, rz = C[i][1]
        for k in range(seg):
            a = 2 * math.pi * k / seg; verts.append(p + X * (rx * math.cos(a)) + n * (rz * math.sin(a)))
        ringw.append(C[i][2])
    for i in range(len(P) - 1):
        for k in range(seg):
            a, b = i * seg + k, i * seg + (k + 1) % seg; faces.append((a, b, b + seg, a + seg))
    me = bpy.data.meshes.new(name + '_tract'); me.from_pydata([tuple(Mr.inverted() @ v) for v in verts], [], faces); me.update()   # open both ends
    tr = bpy.data.objects.new(name + '_SWALLOW_tract', me); coll.objects.link(tr); tr.matrix_world = Mr.copy()
    for i, wd in enumerate(ringw):                                                # each ring follows its bones
        for b, w in wd.items():
            vg = tr.vertex_groups.get(b) or tr.vertex_groups.new(name=b); vg.add(list(range(i * seg, (i + 1) * seg)), w, 'REPLACE')
    # the jaw: the oral rings' lower half on the jaw, the upper half on the head
    for i in range(GATE_AT):
        for k in range(seg):
            v = i * seg + k; s = math.sin(2 * math.pi * k / seg); up = 0.5 + 0.5 * max(-1.0, min(1.0, s * 1.6))
            wd = C[i][2]
            if 'head' in wd and 'lowerjaw' in wd:
                tr.vertex_groups['head'].add([v], up, 'REPLACE'); tr.vertex_groups['lowerjaw'].add([v], 1 - up, 'REPLACE')
    am = tr.modifiers.new('Armature', 'ARMATURE'); am.object = rig
    tr.modifiers.new('Collision', 'COLLISION'); tr.collision.thickness_outer = thick; tr.collision.thickness_inner = thick
    tr.collision.damping = 0.6; tr.collision.cloth_friction = 2.0; tr.collision.use_culling = False
    tr.hide_render = True; tr.display_type = 'WIRE'
    # the gate: a disc across the oropharynx, on her head bone
    g0, gt = P[GATE_AT], T[GATE_AT]; gn = X.cross(gt).normalized(); rx, rz = C[GATE_AT][1]
    gv = [g0] + [g0 + X * (rx * 1.15 * math.cos(2 * math.pi * k / seg)) + gn * (rz * 1.15 * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    gf = [(0, 1 + k, 1 + (k + 1) % seg) for k in range(seg)]
    gme = bpy.data.meshes.new(name + '_gate'); gme.from_pydata([tuple(Mr.inverted() @ v) for v in gv], [], gf); gme.update()
    gate = bpy.data.objects.new(name + '_SWALLOW_gate', gme); coll.objects.link(gate); gate.matrix_world = Mr.copy()
    vg = gate.vertex_groups.new(name='head'); vg.add(list(range(len(gv))), 1.0, 'REPLACE')
    ga = gate.modifiers.new('Armature', 'ARMATURE'); ga.object = rig
    gate.modifiers.new('Collision', 'COLLISION'); gate.collision.thickness_outer = 0.004; gate.collision.use_culling = False
    gate.shape_key_add(name='Basis'); ko = gate.shape_key_add(name='open', from_mix=False)   # open: the disc drawn to a point at its centre
    c0 = Mr.inverted() @ g0
    for k_, v_ in enumerate(ko.data): v_.co = c0 + (v_.co - c0) * 0.01
    gate.hide_render = True; gate.display_type = 'WIRE'
    # the teeth: her teeth as their own hard collider (the mouth bag itself is not one: the bolus must be able to leave it at the back)
    teeth = None
    if mouth is not None and 'upperteeth' in mouth.vertex_groups:
        teeth = mouth.copy(); teeth.data = mouth.data.copy(); teeth.name = name + '_SWALLOW_teeth'; coll.objects.link(teeth)
        gi = {mouth.vertex_groups[n].index for n in ('upperteeth', 'lowerteeth')}
        keep = {v.index for v in teeth.data.vertices if any(g.group in gi and g.weight > 0.5 for g in v.groups)}
        import bmesh
        bm = bmesh.new(); bm.from_mesh(teeth.data); bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keep], context='VERTS'); bm.to_mesh(teeth.data); bm.free()
        for m in list(teeth.modifiers):
            if m.type != 'ARMATURE': teeth.modifiers.remove(m)
        teeth.modifiers.new('Collision', 'COLLISION'); teeth.collision.thickness_outer = 0.001; teeth.collision.damping = 0.8; teeth.collision.use_culling = False
        teeth.hide_render = True; teeth.display_type = 'WIRE'
    return dict(tract=tr, gate=gate, teeth=teeth, centre=[tuple(p) for p in P], tangents=[tuple(t) for t in T], gate_at=GATE_AT, coll=coll)
def open_gate(T, frame, dur=3):
    """The swallow: the gate draws to a point over dur frames from frame (it stops blocking the throat)."""
    kb = T['gate'].data.shape_keys.key_blocks['open']
    for f, v in ((frame - 1, 0.0), (frame + dur, 1.0)): kb.value = v; kb.keyframe_insert('value', frame=f)
def centre_world(T, rig, i):
    """Where ring i of the tract is now (its rings follow her bones): the mean of the ring's evaluated verts."""
    dg = bpy.context.evaluated_depsgraph_get(); e = T['tract'].evaluated_get(dg); me = e.to_mesh(); seg = len(me.vertices) // len(T['centre'])
    v = sum((e.matrix_world @ me.vertices[i * seg + k].co for k in range(seg)), Vector()) / seg; e.to_mesh_clear(); return v
