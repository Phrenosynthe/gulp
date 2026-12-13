"""gulp_burp.py -- Biomechanical Burp / Eructation Dynamics Module for Gulp
(Blender 5.1+ Cycles & EEVEE -- Gemini 4 Neon, Dec 1, 2026).

Implements a physically grounded 4-beat biomechanical burp chain on any Daz G9 / MHX / Diffeo
character rig (with optional `.wav` audio-RMS envelope coupling!):
  1. Pre-burp pressure build: subtle inward diaphragm/epigastric press, chest/sternum rise,
     larynx/neck lift, and brief closed-lip cheek tension.
  2. Reverse upward throat wave: tight bottom-to-top anterior neck/pharynx ripple as gas clears
     the upper esophageal sphincter.
  3. Oral posture & acoustic flutter: rounded "O/uh" jaw drop (or inflated cheek puff for
     `stifled_polite`), subtle head thrust, soft-palate lift + rear-tongue depression, and
     high-frequency (`18-28 Hz`) lip/cheek/throat micro-flutter (procedural or driven live from
     a `.wav` burp recording!).
  4. Relief & reset: chest/sternum drop, optional subtle belly-distension gas decompression,
     optional faint warm breath vapor wisp, and soft jaw close / swallow reset.

Presets:
  - `'stifled_polite'`: Closed/barely-parted mouth, pronounced cheek puff, upward throat ripple.
  - `'casual_open'`:    Medium rounded O-mouth, lively throat + lip flutter, relaxed exhale.
  - `'deep_heavy'`:     Full diaphragm squeeze, strong upward neck wave, wide trumpet lip flare,
                        heavy acoustic vibration, optional warm breath vapor wisp & belly release.
"""
import math
import wave
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from . import gulp_common as GC
from .gulp_common import smoothstep as _sm, gauss as _gauss


BURP_PRESETS = {
    'stifled_polite': dict(
        duration_s=1.15,
        jaw_deg=2.2,
        head_pitch_deg=-1.8,
        chest_lift_deg=-2.5,
        cheek_puff=0.0070,
        lip_round=0.0022,
        lip_flutter=0.0010,
        throat_amp=0.0062,
        diaph_squeeze=0.0055,
        belly_drop=0.015,
        vapor_gain=0.0,
        flutter_hz=26.0,
    ),
    'casual_open': dict(
        duration_s=1.35,
        jaw_deg=14.5,
        head_pitch_deg=-3.2,
        chest_lift_deg=-4.2,
        cheek_puff=0.0028,
        lip_round=0.0052,
        lip_flutter=0.0020,
        throat_amp=0.0085,
        diaph_squeeze=0.0085,
        belly_drop=0.032,
        vapor_gain=0.0,
        flutter_hz=22.0,
    ),
    'deep_heavy': dict(
        duration_s=1.65,
        jaw_deg=23.0,
        head_pitch_deg=-4.8,
        chest_lift_deg=-6.5,
        cheek_puff=0.0038,
        lip_round=0.0078,
        lip_flutter=0.0032,
        throat_amp=0.0115,
        diaph_squeeze=0.0130,
        belly_drop=0.055,
        vapor_gain=0.42,
        flutter_hz=19.0,
    ),
}


def load_wav_envelope(wav_path, fps=30.0):
    """Extract a normalized [0, 1] per-frame RMS amplitude envelope from a PCM `.wav` file
    (stdlib `wave` + `numpy`, zero external dependencies) to lock burp flutter to audio!"""
    with wave.open(wav_path, 'rb') as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sw, np.int16)
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    hop = max(1, int(round(sr / float(fps))))
    n_fr = max(1, int(math.ceil(len(samples) / float(hop))))
    env = np.zeros(n_fr, dtype=np.float64)
    for i in range(n_fr):
        seg = samples[i * hop:(i + 1) * hop]
        env[i] = math.sqrt(float(np.mean(seg * seg))) if len(seg) else 0.0
    mx = float(env.max())
    if mx > 1e-9:
        env /= mx
    return env


def _find_bone(pb, candidates):
    for nm in GC.expand_bone_names(candidates):
        if nm in pb:
            return pb[nm]
    for nm in candidates:
        nl = nm.lower()
        for b in pb:
            if b.name.lower() == nl:
                return b
    return None






def _build_vapor_wisp(mouth_pt, name='GULP_Burp_Vapor', collection=None):
    """Build a soft, layered procedural translucent warm breath-vapor cone/plume emerging from
    the mouth during heavy/cool-air burps (zero shadows, AgX-friendly soft wispy dissipation)."""
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    bm = bmesh.new()
    # 3 nested gossamer teardrop/plume shells for genuine volumetric softness in Cycles/EEVEE
    v_u = []
    for rad_mul in (0.55, 0.82, 1.12):
        n_rings, n_seg = 14, 16
        rings = []
        for i in range(n_rings):
            u = i / float(n_rings - 1)
            # Emerges dead-center from true lip aperture (u=0) forward along -Y and curls gently upward (+Z)
            y_off = -0.006 - 0.135 * u
            z_off = -0.002 + 0.020 * (u ** 1.45)
            r = rad_mul * (0.006 + 0.028 * (u ** 0.85)) * math.sin(max(0.05, min(0.99, u)) * math.pi) ** 0.45
            ring = []
            for j in range(n_seg):
                th = 2.0 * math.pi * j / float(n_seg)
                co = Vector((r * math.cos(th), y_off, z_off + r * math.sin(th)))
                ring.append(bm.verts.new(co))
                v_u.append(u)
            rings.append(ring)
        for i in range(n_rings - 1):
            r0, r1 = rings[i], rings[i + 1]
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name + '_Mesh')
    bm.to_mesh(me); bm.free()
    au = me.attributes.new('vap_u', 'FLOAT', 'POINT')
    au.data.foreach_set('value', np.array(v_u, dtype=np.float32))

    obj = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.location = Vector(mouth_pt)

    # Wispy billow shader driven by Value nodes (`VapAlpha`, `VapTime`)
    mat = bpy.data.materials.get(name + '_Mat') or bpy.data.materials.new(name + '_Mat')
    mat.use_nodes = True
    nt = mat.node_tree; Nn, Ln = nt.nodes, nt.links.new; Nn.clear()
    out = Nn.new('ShaderNodeOutputMaterial')
    tr = Nn.new('ShaderNodeBsdfTransparent'); tr.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf = Nn.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.94, 0.96, 1.0, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.85
    bsdf.inputs['Emission Color'].default_value = (0.92, 0.95, 1.0, 1.0)
    bsdf.inputs['Emission Strength'].default_value = 0.08

    va = Nn.new('ShaderNodeValue'); va.name = 'VapAlpha'; va.outputs[0].default_value = 0.0
    vt = Nn.new('ShaderNodeValue'); vt.name = 'VapTime'; vt.outputs[0].default_value = 0.0

    att_u = Nn.new('ShaderNodeAttribute'); att_u.attribute_name = 'vap_u'
    # Fade smoothly at mouth origin (u=0) and far plume tip (u=1)
    f_in = Nn.new('ShaderNodeMapRange'); f_in.inputs['From Min'].default_value = 0.0; f_in.inputs['From Max'].default_value = 0.18
    f_in.inputs['To Min'].default_value = 0.0; f_in.inputs['To Max'].default_value = 1.0
    Ln(att_u.outputs['Fac'], f_in.inputs['Value'])
    f_out = Nn.new('ShaderNodeMapRange'); f_out.inputs['From Min'].default_value = 0.35; f_out.inputs['From Max'].default_value = 1.0
    f_out.inputs['To Min'].default_value = 1.0; f_out.inputs['To Max'].default_value = 0.0
    Ln(att_u.outputs['Fac'], f_out.inputs['Value'])
    f_env = Nn.new('ShaderNodeMath'); f_env.operation = 'MULTIPLY'
    Ln(f_in.outputs['Result'], f_env.inputs[0]); Ln(f_out.outputs['Result'], f_env.inputs[1])

    tc = Nn.new('ShaderNodeTexCoord')
    nz = Nn.new('ShaderNodeTexNoise'); nz.noise_dimensions = '4D'
    nz.inputs['Scale'].default_value = 34.0; nz.inputs['Detail'].default_value = 5.0
    Ln(tc.outputs['Object'], nz.inputs['Vector']); Ln(vt.outputs[0], nz.inputs['W'])
    n_mr = Nn.new('ShaderNodeMapRange'); n_mr.inputs['From Min'].default_value = 0.46; n_mr.inputs['From Max'].default_value = 0.82
    n_mr.inputs['To Min'].default_value = 0.0; n_mr.inputs['To Max'].default_value = 0.18
    Ln(nz.outputs['Fac'], n_mr.inputs['Value'])

    # Stronger Fresnel edge fade (`Facing^2.2`) so plume shells dissolve invisibly with zero geometric rim!
    lw = Nn.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.45
    inv_f = Nn.new('ShaderNodeMath'); inv_f.operation = 'SUBTRACT'
    inv_f.inputs[0].default_value = 1.0; Ln(lw.outputs['Facing'], inv_f.inputs[1])
    inv_f2 = Nn.new('ShaderNodeMath'); inv_f2.operation = 'POWER'
    Ln(inv_f.outputs['Value'], inv_f2.inputs[0]); inv_f2.inputs[1].default_value = 2.4

    m1 = Nn.new('ShaderNodeMath'); m1.operation = 'MULTIPLY'; Ln(f_env.outputs['Value'], m1.inputs[0]); Ln(n_mr.outputs['Result'], m1.inputs[1])
    m2 = Nn.new('ShaderNodeMath'); m2.operation = 'MULTIPLY'; Ln(m1.outputs['Value'], m2.inputs[0]); Ln(inv_f2.outputs['Value'], m2.inputs[1])
    m3 = Nn.new('ShaderNodeMath'); m3.operation = 'MULTIPLY'; Ln(m2.outputs['Value'], m3.inputs[0]); Ln(va.outputs[0], m3.inputs[1])

    lp = Nn.new('ShaderNodeLightPath')
    no_sh = Nn.new('ShaderNodeMath'); no_sh.operation = 'SUBTRACT'
    no_sh.inputs[0].default_value = 1.0; Ln(lp.outputs['Is Shadow Ray'], no_sh.inputs[1])
    m4 = Nn.new('ShaderNodeMath'); m4.operation = 'MULTIPLY'; Ln(m3.outputs['Value'], m4.inputs[0]); Ln(no_sh.outputs['Value'], m4.inputs[1])

    mx = Nn.new('ShaderNodeMixShader'); Ln(m4.outputs['Value'], mx.inputs['Fac'])
    Ln(tr.outputs['BSDF'], mx.inputs[1]); Ln(bsdf.outputs['BSDF'], mx.inputs[2])
    Ln(mx.outputs['Shader'], out.inputs['Surface'])
    obj.data.materials.append(mat)
    obj.hide_render = True
    return obj, mat


def attach_burp(rig, body_mesh, mouth_mesh=None, enable_vapor=True, name='GULP_Burp'):
    """Attach the Gulp Biomechanical Burp stack (reverse throat wave + cheek puff + rounded lip
    flare/flutter + diaphragm squeeze + jaw/head/chest kinematics + optional warm vapor wisp)
    to any Daz G9 / MHX / Diffeo character!"""
    pb = rig.pose.bones
    b_jaw   = _find_bone(pb, ('lowerjaw', 'lowerJaw', 'jaw', 'Jaw', 'DEF-jaw'))
    b_head  = _find_bone(pb, ('head', 'Head', 'DEF-spine.006'))
    b_neck  = _find_bone(pb, ('neck', 'neckLower', 'neck1', 'DEF-spine.004'))
    b_chest = _find_bone(pb, ('chest-1', 'chestUpper', 'chest', 'chestLower', 'spine.003'))
    b_spine = _find_bone(pb, ('spine', 'abdomenLower', 'abdomenUpper', 'spine.001'))
    b_tongue = _find_bone(pb, ('tongue01', 'tongue02', 'tongue', 'Tongue01'))

    # Measure key anatomical landmarks in `body_mesh` LOCAL REST SPACE (pose/location/rotation/scale invariant!)
    r2b = GC.rig_to_body_rest_matrix(body_mesh, rig)
    b2r = r2b.inverted()
    def _bz(b, fallback):
        return float((r2b @ rig.data.bones[b.name].head_local).z) if b else fallback
    def _bpt(b, fallback):
        return np.array(r2b @ rig.data.bones[b.name].head_local, dtype=np.float64) if b else np.array(fallback)

    z_chest = _bz(b_chest, 1.32)
    z_neck  = _bz(b_neck,  1.47)
    z_head  = _bz(b_head,  1.56)
    p_jaw   = _bpt(b_jaw, (0.0, -0.055, z_head + 0.010))
    # Find TRUE lip aperture center (`mouth_ctr`) & exact upper-lip ceiling (`z_lip_top`) in REST SPACE!
    lip_vidx = set()
    lip_mat_ids = {i for i, m in enumerate(body_mesh.data.materials) if m and 'lip' in m.name.lower()}
    if lip_mat_ids:
        for poly in body_mesh.data.polygons:
            if poly.material_index in lip_mat_ids:
                lip_vidx.update(poly.vertices)
    if len(lip_vidx) >= 20:
        la = np.array([list(body_mesh.data.vertices[vi].co) for vi in lip_vidx], dtype=np.float64)
        mouth_ctr = Vector((float(la[:, 0].mean()), float(np.percentile(la[:, 1], 25)), float(np.median(la[:, 2]))))
        z_lip_top = float(np.percentile(la[:, 2], 95))
        z_lip_bot = float(np.percentile(la[:, 2], 5))
    elif mouth_mesh is not None and len(mouth_mesh.data.vertices) > 20:
        m2b = body_mesh.matrix_world.inverted() @ mouth_mesh.matrix_world
        ma = np.array([list(m2b @ v.co) for v in mouth_mesh.data.vertices], dtype=np.float64)
        ant = ma[ma[:, 1] <= float(np.percentile(ma[:, 1], 18))]
        mouth_ctr = Vector((0.0, float(ant[:, 1].mean()) - 0.012, float(np.median(ant[:, 2]))))
        z_lip_top = float(mouth_ctr.z) + 0.009
        z_lip_bot = float(mouth_ctr.z) - 0.010
    else:
        mouth_ctr = Vector((0.0, float(p_jaw[1]) - 0.055, float(p_jaw[2]) - 0.018))
        z_lip_top = float(mouth_ctr.z) + 0.009
        z_lip_bot = float(mouth_ctr.z) - 0.010

    vg_names = ('GULP_Burp_Throat', 'GULP_Burp_Cheeks', 'GULP_Burp_Lips', 'GULP_Burp_Diaph')
    vgs = {}
    for vn in vg_names:
        if vn in body_mesh.vertex_groups:
            body_mesh.vertex_groups.remove(body_mesh.vertex_groups[vn])
        vgs[vn] = body_mesh.vertex_groups.new(name=vn)

    z_th_bot = z_neck - 0.055
    z_th_top = float(z_lip_bot) - 0.022
    z_di_bot = z_chest - 0.175
    z_di_top = z_chest + 0.015
    cnts = {k: 0 for k in vg_names}
    max_z_chk, max_z_lip = -9.0, -9.0

    for v in body_mesh.data.vertices:
        pw = v.co
        # 1. Anterior throat/neck
        if z_th_bot < pw.z < z_th_top and abs(pw.x) < 0.058 and pw.y < -0.005:
            uz = (pw.z - z_th_bot) / max(z_th_top - z_th_bot, 1e-4)
            w = (math.sin(math.pi * uz) ** 0.85) * math.exp(-0.5 * (pw.x / 0.030) ** 2) * _sm((-pw.y - 0.010) / 0.035)
            if w > 0.02:
                vgs['GULP_Burp_Throat'].add([v.index], float(w), 'REPLACE'); cnts['GULP_Burp_Throat'] += 1
        # 2. Bilateral LOWER buccal cheeks ONLY (hard zero above `z_lip_top + 0.003` -> zero upper-cheek/zygomatic bulge!)
        z_ck_ceil = z_lip_top + 0.003
        z_ck_floor = z_lip_bot - 0.022
        if abs(pw.x) > 0.022 and abs(pw.x) < 0.062 and z_ck_floor < pw.z < z_ck_ceil and pw.y < -0.032:
            dx_m = abs(pw.x) - 0.040
            dz_m = pw.z - (float(mouth_ctr.z) - 0.006)
            ceil_fade = _sm((z_ck_ceil - pw.z) / 0.008)
            floor_fade = _sm((pw.z - z_ck_floor) / 0.008)
            w = math.exp(-0.5 * (dx_m / 0.013) ** 2) * math.exp(-0.5 * (dz_m / 0.010) ** 2) * ceil_fade * floor_fade * _sm((-pw.y - 0.038) / 0.040)
            if w > 0.02:
                vgs['GULP_Burp_Cheeks'].add([v.index], float(w), 'REPLACE'); cnts['GULP_Burp_Cheeks'] += 1
                max_z_chk = max(max_z_chk, float(pw.z))
        # 3. Lip ring ONLY (hard zero above `z_lip_top + 0.004` -> mathematically ZERO nose/nostril vibration!)
        z_lp_ceil = z_lip_top + 0.004
        z_lp_floor = z_lip_bot - 0.008
        if abs(pw.x) < 0.032 and z_lp_floor < pw.z < z_lp_ceil and pw.y < (float(mouth_ctr.y) + 0.026):
            d_lip = math.hypot(pw.x / 0.026, (pw.z - float(mouth_ctr.z)) / 0.012)
            ceil_fade = _sm((z_lp_ceil - pw.z) / 0.005)
            floor_fade = _sm((pw.z - z_lp_floor) / 0.005)
            w = math.exp(-0.5 * (d_lip / 0.72) ** 2) * ceil_fade * floor_fade * _sm((float(mouth_ctr.y) + 0.024 - pw.y) / 0.018)
            if w > 0.02:
                vgs['GULP_Burp_Lips'].add([v.index], float(w), 'REPLACE'); cnts['GULP_Burp_Lips'] += 1
                max_z_lip = max(max_z_lip, float(pw.z))
        # 4. Epigastric diaphragm region
        if z_di_bot < pw.z < z_di_top and abs(pw.x) < 0.145 and pw.y < 0.010:
            uz = (pw.z - z_di_bot) / max(z_di_top - z_di_bot, 1e-4)
            w = (math.sin(math.pi * uz) ** 1.1) * math.exp(-0.5 * (pw.x / 0.085) ** 2) * _sm((-pw.y - 0.025) / 0.065)
            if w > 0.02:
                vgs['GULP_Burp_Diaph'].add([v.index], float(w), 'REPLACE'); cnts['GULP_Burp_Diaph'] += 1

    # Build Geometry Nodes deformer on `body_mesh` (placed BEFORE Armature so it works in ANY pose!)
    for m in list(body_mesh.modifiers):
        if m.name in (name, name + '_Smooth'):
            body_mesh.modifiers.remove(m)
    ng_name = f'{name}_GN_{body_mesh.name}'
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        ng.nodes.clear(); ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(ng_name, 'GeometryNodeTree')
    Nn, Ln = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def _fs(sname, default):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = float(default); return s

    _fs('ThroatWaveZ', z_th_bot)
    _fs('ThroatAmp', 0.0)
    _fs('CheekPuff', 0.0)
    _fs('LipRound', 0.0)
    _fs('LipFlutter', 0.0)
    _fs('DiaphSqueeze', 0.0)

    gi, go = Nn.new('NodeGroupInput'), Nn.new('NodeGroupOutput')
    sp = Nn.new('GeometryNodeSetPosition')
    Ln(gi.outputs['Geometry'], sp.inputs['Geometry']); Ln(sp.outputs['Geometry'], go.inputs['Geometry'])
    pos = Nn.new('GeometryNodeInputPosition')
    nrm = Nn.new('GeometryNodeInputNormal')
    sep = Nn.new('ShaderNodeSeparateXYZ'); Ln(pos.outputs['Position'], sep.inputs['Vector'])

    def _att(aname):
        n = Nn.new('GeometryNodeInputNamedAttribute'); n.data_type = 'FLOAT'; n.inputs['Name'].default_value = aname
        return n.outputs['Attribute']
    def _m(op, a, b):
        n = Nn.new('ShaderNodeMath'); n.operation = op
        if isinstance(a, (int, float)): n.inputs[0].default_value = float(a)
        else: Ln(a, n.inputs[0])
        if isinstance(b, (int, float)): n.inputs[1].default_value = float(b)
        else: Ln(b, n.inputs[1])
        return n.outputs[0]
    def _u(op, a):
        n = Nn.new('ShaderNodeMath'); n.operation = op; Ln(a, n.inputs[0]); return n.outputs[0]
    def _vsc(vec_or_const, sc_sock):
        n = Nn.new('ShaderNodeVectorMath'); n.operation = 'SCALE'
        if isinstance(vec_or_const, tuple): n.inputs[0].default_value = vec_or_const
        else: Ln(vec_or_const, n.inputs[0])
        Ln(sc_sock, n.inputs['Scale'])
        return n.outputs['Vector']
    def _vadd(a, b):
        n = Nn.new('ShaderNodeVectorMath'); n.operation = 'ADD'
        Ln(a, n.inputs[0]); Ln(b, n.inputs[1]); return n.outputs['Vector']

    dz_th = _m('DIVIDE', _m('SUBTRACT', sep.outputs['Z'], gi.outputs['ThroatWaveZ']), 0.022)
    g_th = _u('EXPONENT', _m('MULTIPLY', -0.5, _m('POWER', dz_th, 2.0)))
    off_th = _vsc((0.0, -0.92, 0.20), _m('MULTIPLY', _m('MULTIPLY', g_th, _att('GULP_Burp_Throat')), gi.outputs['ThroatAmp']))
    off_ck = _vsc(nrm.outputs['Normal'], _m('MULTIPLY', _att('GULP_Burp_Cheeks'), gi.outputs['CheekPuff']))
    off_lip_r = _vsc((0.0, -1.0, 0.0), _m('MULTIPLY', _att('GULP_Burp_Lips'), gi.outputs['LipRound']))
    off_lip_f = _vsc(nrm.outputs['Normal'], _m('MULTIPLY', _att('GULP_Burp_Lips'), gi.outputs['LipFlutter']))
    off_di = _vsc((0.0, 1.0, 0.15), _m('MULTIPLY', _att('GULP_Burp_Diaph'), gi.outputs['DiaphSqueeze']))

    tot = _vadd(_vadd(off_th, off_ck), _vadd(_vadd(off_lip_r, off_lip_f), off_di))
    Ln(tot, sp.inputs['Offset'])

    mod = body_mesh.modifiers.new(name, 'NODES'); mod.node_group = ng
    GC.move_before_armature(body_mesh, [name])
    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}

    mouth_ctr_w = body_mesh.matrix_world @ mouth_ctr
    vapor_obj, vapor_mat = (_build_vapor_wisp(mouth_ctr_w, name=name + '_Vapor') if enable_vapor else (None, None))
    # Store rest-space mouth offset relative to head bone (completely independent of rig.matrix_world!)
    head_rest_inv = rig.data.bones[b_head.name].matrix_local.inverted() if b_head is not None else None
    mouth_in_head = (head_rest_inv @ (b2r @ mouth_ctr)) if head_rest_inv is not None else mouth_ctr.copy()

    # Snapshot rest bone rotations so additive burp motion never permanently drifts pose
    bones = {'jaw': b_jaw, 'head': b_head, 'neck': b_neck, 'chest': b_chest, 'spine': b_spine, 'tongue': b_tongue}
    rest_rot = {}
    for k, b in bones.items():
        if b is not None:
            b.rotation_mode = 'XYZ'
            rest_rot[k] = b.rotation_euler.copy()

    print(f'[gulp_burp] Attached to {rig.name}/{body_mesh.name}: jaw={b_jaw.name if b_jaw else None}, '
          f'head={b_head.name if b_head else None}, lip_z=[{z_lip_bot:.3f}, {z_lip_top:.3f}], '
          f'max_z_cheek={max_z_chk:.3f}, max_z_lip={max_z_lip:.3f}, masks={cnts}', flush=True)
    GC.require_mask(sum(cnts.values()), 'attach_burp', body_mesh.name)
    return dict(
        rig=rig, body=body_mesh, mouth=mouth_mesh, mod=mod, socks=socks,
        bones=bones, rest_rot=rest_rot,
        z_th_bot=z_th_bot, z_th_top=z_th_top, mouth_ctr=mouth_ctr, mouth_in_head=mouth_in_head,
        vapor_obj=vapor_obj, vapor_mat=vapor_mat,
    )


def eval_burp(handle, t_local_s, preset='casual_open', wav_env=None, fps=30.0,
              belly_handle=None):
    """Evaluate and apply the 4-beat biomechanical burp state at local time `t_local_s` (seconds
    since burp onset). Returns a dict of live channel values for logging/HUDs."""
    cfg = BURP_PRESETS.get(preset, BURP_PRESETS['casual_open'])
    dur = float(cfg['duration_s'])
    u = float(t_local_s) / max(dur, 1e-6)

    if u < 0.0 or u > 1.0:
        # Reset cleanly to rest outside the burp window
        for k, b in handle['bones'].items():
            if b is not None and k in handle['rest_rot']:
                b.rotation_euler = handle['rest_rot'][k].copy()
        for k in ('ThroatAmp', 'CheekPuff', 'LipRound', 'LipFlutter', 'DiaphSqueeze'):
            handle['mod'][handle['socks'][k]] = 0.0
        if handle['vapor_obj'] is not None:
            handle['vapor_obj'].hide_render = True
        handle['body'].update_tag()
        return dict(u=u, jaw_deg=0.0, throat_amp=0.0, vapor=0.0)

    # Beat 1 (u: 0.00 -> 0.24): Pressure build (diaphragm squeeze, chest lift, slight closed-lip tension)
    b1_build = _gauss(u, 0.16, 0.095)
    # Beat 2 (u: 0.14 -> 0.36): Reverse upward throat wave sweeping clavicle -> larynx -> pharynx!
    u_th = max(0.0, min(1.0, (u - 0.12) / 0.26))
    th_z = handle['z_th_bot'] + (handle['z_th_top'] - handle['z_th_bot']) * _sm(u_th)
    th_env = math.sin(math.pi * u_th) if 0.0 < u_th < 1.0 else 0.0

    # Beat 3 (u: 0.24 -> 0.72): Oral release + high-frequency acoustic flutter (optionally WAV-driven!)
    rel_env = _sm((u - 0.20) / 0.12) * (1.0 - _sm((u - 0.62) / 0.16))
    if wav_env is not None and len(wav_env) > 0:
        idx = min(len(wav_env) - 1, max(0, int(round(t_local_s * float(fps)))))
        ac_mod = float(wav_env[idx])
    else:
        # Natural modulated burp formant burst (two subtle vocalized swells!)
        ac_mod = rel_env * (0.65 + 0.35 * math.sin(2.0 * math.pi * 2.4 * t_local_s) ** 2)

    flutter_osc = math.sin(2.0 * math.pi * float(cfg['flutter_hz']) * t_local_s)
    # Beat 4 (u: 0.68 -> 1.00): Relief exhale & soft chest settle
    b4_relief = _gauss(u, 0.80, 0.12)

    # Bone kinematics
    jaw_deg = float(cfg['jaw_deg']) * (0.85 * rel_env + 0.15 * ac_mod * (0.5 + 0.5 * flutter_osc))
    head_deg = float(cfg['head_pitch_deg']) * (0.45 * b1_build + 1.0 * rel_env - 0.35 * b4_relief)
    chest_deg = float(cfg['chest_lift_deg']) * (0.85 * b1_build + 0.55 * rel_env - 0.50 * b4_relief)

    bones, rest = handle['bones'], handle['rest_rot']
    if bones['jaw'] is not None:
        e = rest['jaw'].copy(); e.x += math.radians(jaw_deg); bones['jaw'].rotation_euler = e
    if bones['head'] is not None:
        e = rest['head'].copy(); e.x += math.radians(head_deg); bones['head'].rotation_euler = e
    if bones['neck'] is not None:
        e = rest['neck'].copy(); e.x += math.radians(0.45 * head_deg); bones['neck'].rotation_euler = e
    if bones['chest'] is not None:
        e = rest['chest'].copy(); e.x += math.radians(chest_deg); bones['chest'].rotation_euler = e
    if bones['tongue'] is not None:
        # Depress rear tongue dorsum during gas release to open airway cleanly
        e = rest['tongue'].copy(); e.x += math.radians(10.0 * rel_env); bones['tongue'].rotation_euler = e

    # Surface Geometry Nodes deformations
    mod, socks = handle['mod'], handle['socks']
    throat_amp = float(cfg['throat_amp']) * (th_env + 0.28 * ac_mod * abs(flutter_osc))
    cheek_puff = float(cfg['cheek_puff']) * (0.55 * b1_build + (1.0 if preset == 'stifled_polite' else 0.55) * rel_env)
    lip_round  = float(cfg['lip_round']) * rel_env
    lip_flut   = float(cfg['lip_flutter']) * ac_mod * flutter_osc
    diaph_sq   = float(cfg['diaph_squeeze']) * (b1_build + 0.45 * rel_env)

    mod[socks['ThroatWaveZ']]  = float(th_z)
    mod[socks['ThroatAmp']]    = float(throat_amp)
    mod[socks['CheekPuff']]    = float(cheek_puff)
    mod[socks['LipRound']]     = float(lip_round)
    mod[socks['LipFlutter']]   = float(lip_flut)
    mod[socks['DiaphSqueeze']] = float(diaph_sq)
    handle['body'].update_tag()

    # Optional warm breath vapor wisp emerging strictly from the live parted lips!
    vap_alpha = float(cfg['vapor_gain']) * _sm((u - 0.25) / 0.14) * (1.0 - _sm((u - 0.68) / 0.28))
    if handle['vapor_obj'] is not None and handle['vapor_mat'] is not None:
        handle['vapor_obj'].hide_render = (vap_alpha < 0.01)
        if bones['head'] is not None:
            mw_head = handle['rig'].matrix_world @ bones['head'].matrix
            handle['vapor_obj'].location = mw_head @ handle['mouth_in_head']
        s_grow = 0.55 + 0.72 * _sm((u - 0.24) / 0.62)
        handle['vapor_obj'].scale = Vector((s_grow, s_grow, s_grow))
        nt = handle['vapor_mat'].node_tree
        nt.nodes['VapAlpha'].outputs[0].default_value = float(vap_alpha)
        nt.nodes['VapTime'].outputs[0].default_value = float(1.8 * t_local_s)

    # Optional coupled belly gas decompression (subtle 2-6% fullness dip!)
    if belly_handle is not None and 'dist_h' in belly_handle:
        pass  # Caller can read `belly_release_delta` below and apply to `GS.set_distension`

    return dict(
        u=u, jaw_deg=jaw_deg, throat_amp=throat_amp, cheek_puff=cheek_puff,
        lip_round=lip_round, lip_flutter=lip_flut, vapor=vap_alpha,
        belly_release_delta=-float(cfg['belly_drop']) * _sm((u - 0.28) / 0.50),
    )


def key_burp(handle, start_frame, preset='casual_open', fps=30.0, wav_path=None):
    """Bake a complete 4-beat biomechanical burp directly into keyframes starting at `start_frame`!"""
    cfg = BURP_PRESETS.get(preset, BURP_PRESETS['casual_open'])
    wav_env = load_wav_envelope(wav_path, fps=fps) if wav_path else None
    n_f = int(round(float(cfg['duration_s']) * float(fps))) + 4
    mod, socks = handle['mod'], handle['socks']
    for i in range(-1, n_f + 2):
        fr = int(start_frame) + i
        t_s = i / float(fps)
        eval_burp(handle, t_s, preset=preset, wav_env=wav_env, fps=fps)
        for k, b in handle['bones'].items():
            if b is not None:
                b.keyframe_insert('rotation_euler', frame=fr)
        for sk in ('ThroatWaveZ', 'ThroatAmp', 'CheekPuff', 'LipRound', 'LipFlutter', 'DiaphSqueeze'):
            mod.keyframe_insert(data_path=f'["{socks[sk]}"]', frame=fr)
    print(f'[gulp_burp] Keyframed {preset} burp: frames {start_frame}..{start_frame + n_f} ({cfg["duration_s"]:.2f}s @ {fps:.0f}fps)', flush=True)
    return start_frame, start_frame + n_f
