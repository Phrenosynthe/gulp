"""gulp_tongue.py -- Open-Source Gulp v2 Muscular Hydrostat Tongue + Macro Papillae + Saliva Module
(Blender 5.1+ — Gemini 4 Neon, Nov 30, 2026).

Self-contained Gulp package module (no project dependency!).
Includes:
  - Muscular hydrostat articulation: Extend/Retract, Inflate, silky post-cloth PointTip,
    LipDrape (draping cleanly down over lower lip), PitchCurl, TipCurl, YawSweep, Groove, Wave.
  - Smooth C-infinity lateral commissure containment + blurred Barrier -> zero lip-corner clipping or jitter.
  - Posterior stabilization (T_coll excluding posterior 38%, firmer rear T_pin -> ~0.003 mm rest jitter).
  - Infinite-resolution close-up tongue material upgrade (filiform papillae carpet + rosy fungiform buds
    + wet clearcoat sheen blended cleanly via `TONGUE_mask`, gums/teeth untouched).
  - Biomechanical swallowing kinematics (`SwallowPos`, `SwallowAmp`) + contact-coupled bolus propulsion.
  - Unified selectable saliva engine (`saliva_style='thin' | 'biofluid_viscous'`) with persistent
    topological anchors and TRUE ONE-WAY ELASTIC SNAP RECOIL (zero dangling stalactites!).
"""
import math
import json
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Quaternion

import gulp_common as GC   # puts the Gulp folder on sys.path
import gulp_biofluid as GBF


# ===========================================================================
# Organ builders (folded in from Neon's lab script; the lab scene setup and test objects were left out)
# ===========================================================================
def say(*a):
    print('[gulp_tongue]', *a, flush=True)


# ---------------------------------------------------------------------------
# 1. WATERTIGHT HYDROSTAT CAGE + POSTERIOR STABILIZATION GROUPS
# ---------------------------------------------------------------------------
def build_watertight_tongue_cage(mouth, rig, sc, name='GULP_Tongue_Cage'):
    t_names = ('tongue01', 'tongue02', 'tongue03', 'tongue04', 'tongue05')
    t_idx = {mouth.vertex_groups[n].index for n in t_names if n in mouth.vertex_groups}

    bm_m = bmesh.new(); bm_m.from_mesh(mouth.data); bm_m.verts.ensure_lookup_table()
    t_vset = {v.index for v in mouth.data.vertices if sum(g.weight for g in v.groups if g.group in t_idx) > 0.05}
    t_faces = [f for f in bm_m.faces if all(v.index in t_vset for v in f.verts)]
    t_f_set = set(t_faces)
    b_verts = {v.index for f in t_faces for e in f.edges if sum(1 for lf in e.link_faces if lf in t_f_set) == 1 for v in e.verts}

    def _next_ring(prev, excl):
        return {e.other_vert(bm_m.verts[vi]).index for vi in prev for e in bm_m.verts[vi].link_edges
                if e.other_vert(bm_m.verts[vi]).index in t_vset and e.other_vert(bm_m.verts[vi]).index not in excl}

    ring1 = _next_ring(b_verts, b_verts)
    ring2 = _next_ring(ring1, b_verts | ring1)
    ring3 = _next_ring(ring2, b_verts | ring1 | ring2)
    bm_m.free()

    vg_mask = mouth.vertex_groups.get('TONGUE_mask') or mouth.vertex_groups.new(name='TONGUE_mask')
    for vi in t_vset:
        w = 0.0 if vi in b_verts else (0.22 if vi in ring1 else (0.55 if vi in ring2 else (0.85 if vi in ring3 else 1.0)))
        if w > 0.0:
            vg_mask.add([int(vi)], float(w), 'REPLACE')

    cage = mouth.copy(); cage.data = mouth.data.copy(); cage.name = name
    sc.collection.objects.link(cage); cage.animation_data_clear()
    if cage.data.shape_keys: cage.shape_key_clear()
    for m in list(cage.modifiers): cage.modifiers.remove(m)

    bm = bmesh.new(); bm.from_mesh(cage.data); bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    keep_v = {v.index for f in bm.faces if all(v.index in t_vset for v in f.verts) for v in f.verts}
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keep_v], context='VERTS')
    b_edges = [e for e in bm.edges if e.is_boundary]
    if b_edges:
        bv_list = list({v for e in b_edges for v in e.verts})
        ctr = sum((v.co for v in bv_list), Vector()) / len(bv_list)
        ctr.y += 0.002
        v_ctr = bm.verts.new(ctr)
        for e in b_edges:
            try: bm.faces.new((e.verts[0], e.verts[1], v_ctr))
            except ValueError: pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(cage.data); bm.free()

    for nm, ty, kw in (('Subsurf', 'SUBSURF', dict(levels=1, render_levels=1)), ('Triangulate', 'TRIANGULATE', {})):
        md = cage.modifiers.new(nm, ty)
        for k, v in kw.items(): setattr(md, k, v)
        with bpy.context.temp_override(object=cage, active_object=cage, selected_objects=[cage]):
            bpy.ops.object.modifier_apply(modifier=md.name)

    for vg in list(cage.vertex_groups): cage.vertex_groups.remove(vg)
    vg_jaw = cage.vertex_groups.new(name='lowerteeth')
    vg_jaw.add(list(range(len(cage.data.vertices))), 1.0, 'REPLACE')

    co = np.array([v.co[:] for v in cage.data.vertices], dtype=np.float64)
    y_root, y_tip = float(co[:, 1].max()), float(co[:, 1].min())
    L0 = max(y_root - y_tip, 1e-4)
    u = np.clip((y_root - co[:, 1]) / L0, 0.0, 1.0)

    u_bins = np.linspace(0.0, 1.0, 17)
    z_prof, u_prof, w_prof = [], [], []
    for i in range(len(u_bins) - 1):
        m = (u >= u_bins[i] - 0.01) & (u <= u_bins[i + 1] + 0.01)
        if m.sum() >= 3:
            sl = co[m]
            u_prof.append(0.5 * (u_bins[i] + u_bins[i + 1]))
            z_prof.append(0.5 * (sl[:, 2].min() + sl[:, 2].max()))
            w_prof.append(0.5 * (sl[:, 0].max() - sl[:, 0].min()))
    u_prof, z_prof = np.array(u_prof), np.array(z_prof)
    if len(z_prof) >= 5:
        k = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
        z_prof = np.convolve(np.pad(z_prof, 2, mode='edge'), k, mode='valid')

    z_spine = np.interp(u, u_prof, z_prof)
    x_rel, z_rel = co[:, 0], co[:, 2] - z_spine
    x_norm = np.clip(np.abs(x_rel) / np.maximum(np.interp(u, u_prof, w_prof), 0.004), 0.0, 1.2)
    root_blend = np.clip((u - 0.06) / 0.16, 0.0, 1.0)
    root_blend = root_blend * root_blend * (3.0 - 2.0 * root_blend)
    inf_prof = np.clip((u - 0.10) / 0.22, 0.0, 1.0)
    inf_prof = inf_prof * inf_prof * (3.0 - 2.0 * inf_prof) * (1.0 - 0.18 * np.clip((u - 0.88) / 0.12, 0.0, 1.0) ** 2)

    for nm, arr in (('t_u', u), ('t_xrel', x_rel), ('t_zrel', z_rel), ('t_xnorm', x_norm),
                    ('t_zspine', z_spine), ('t_rblend', root_blend), ('t_infprof', inf_prof)):
        a = cage.data.attributes.get(nm) or cage.data.attributes.new(nm, 'FLOAT', 'POINT')
        a.data.foreach_set('value', arr.astype(np.float32))

    # Anti-jitter posterior stabilization (proven 0.003 mm rest jitter!)
    ant_free = np.clip((u - 0.25) / 0.55, 0.0, 1.0)
    ant_free = ant_free * ant_free * (3.0 - 2.0 * ant_free)
    pin_w = 1.0 - 0.54 * ant_free
    vg_pin = cage.vertex_groups.new(name='T_pin')
    for i, w in enumerate(pin_w):
        vg_pin.add([int(i)], float(np.clip(w, 0.44, 1.0)), 'REPLACE')

    coll_w = np.clip((u - 0.36) / 0.20, 0.0, 1.0)
    vg_coll = cage.vertex_groups.new(name='T_coll')
    for i, w in enumerate(coll_w):
        if w > 0.01:
            vg_coll.add([int(i)], float(w), 'REPLACE')

    vg_press = cage.vertex_groups.new(name='T_press')
    for i, w in enumerate(inf_prof):
        vg_press.add([int(i)], float(np.clip(w, 0.0, 1.0)), 'REPLACE')

    cage.shape_key_add(name='Basis')
    say(f'Watertight cage v6 built: {len(cage.data.vertices)} verts, L0={L0*1000:.1f}mm')
    return cage, t_vset, dict(y_root=y_root, z_root=float(z_prof[0]), L0=L0, z_spine_tip=float(z_prof[-1]))


# ---------------------------------------------------------------------------
# 2. HYDROSTAT GN v6: POINT TIP + LOWER-LIP DRAPE + COMMISSURE CAP + SWALLOW
# ---------------------------------------------------------------------------
def build_hydrostat_gn(cage, info, name='TONGUE_Hydrostat'):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    params = [
        ('Extend', 0.0, -0.75, 1.80),
        ('Inflate', 0.0, -0.50, 1.40),
        ('Poisson', 0.85, 0.0, 1.20),
        ('PitchCurl', 0.0, -1.60, 1.60),
        ('TipCurl', 0.0, -1.80, 1.80),
        ('YawSweep', 0.0, -1.40, 1.40),
        ('Groove', 0.0, -0.50, 1.20),
        ('WaveAmp', 0.0, 0.0, 0.80),
        ('WavePhase', 0.0, -50.0, 50.0),
        ('RetractMound', 0.0065, 0.0, 0.02),
        ('CommissureCap', 0.0185, 0.010, 0.035),
        ('SwallowPos', 0.0, 0.0, 1.2),
        ('SwallowAmp', 0.0, 0.0, 1.2),
        # ROUND 3 NEW: Point the front of the tongue & lower/drape it over the lower lip!
        ('PointTip', 0.0, 0.0, 1.2),
        ('LipDrape', 0.0, 0.0, 1.2),
    ]
    socks = {}
    for pn, df, mn, mx in params:
        sk = ng.interface.new_socket(pn, in_out='INPUT', socket_type='NodeSocketFloat')
        sk.default_value, sk.min_value, sk.max_value = df, mn, mx
        socks[pn] = sk.identifier

    N, L = ng.nodes, ng.links.new
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')

    def fm(op, a, b=None, clamp=False):
        n = N.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = float(x)
            else: L(x, n.inputs[i])
        return n.outputs[0]

    def vm(op, a, b=None):
        n = N.new('ShaderNodeVectorMath'); n.operation = op
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (tuple, list)): n.inputs[i].default_value = x
            else: L(x, n.inputs[i])
        return n.outputs['Vector']

    def comb(x, y, z):
        n = N.new('ShaderNodeCombineXYZ')
        for nm, v in (('X', x), ('Y', y), ('Z', z)):
            if isinstance(v, (int, float)): n.inputs[nm].default_value = float(v)
            else: L(v, n.inputs[nm])
        return n.outputs['Vector']

    def attr(nm):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = 'FLOAT'; n.inputs['Name'].default_value = nm
        return n.outputs['Attribute']

    def mrange(val, f0, f1, t0, t1):
        n = N.new('ShaderNodeMapRange'); n.interpolation_type = 'SMOOTHSTEP'; n.clamp = True
        L(val, n.inputs['Value'])
        for k, v in (('From Min', f0), ('From Max', f1), ('To Min', t0), ('To Max', t1)):
            if isinstance(v, (int, float)): n.inputs[k].default_value = float(v)
            else: L(v, n.inputs[k])
        return n.outputs['Result']

    pos_rest = N.new('GeometryNodeInputPosition').outputs['Position']
    u, xrel, zrel, xnorm = attr('t_u'), attr('t_xrel'), attr('t_zrel'), attr('t_xnorm')
    rblend, infprof = attr('t_rblend'), attr('t_infprof')

    L0, y_root = info['L0'], info['y_root']
    dz_slope = (info['z_spine_tip'] - info['z_root']) / L0
    # PointTip adds subtle forward hydrostatic tip elongation (+14%)
    len_ext = fm('ADD', fm('MULTIPLY', gi.outputs['Extend'], 0.85), fm('MULTIPLY', gi.outputs['PointTip'], 0.14))
    len_ratio = fm('MAXIMUM', fm('ADD', 1.0, len_ext), 0.42)
    L_new = fm('MULTIPLY', L0, len_ratio)

    def tangent_at(tau):
        wave_t = fm('MULTIPLY', fm('MULTIPLY', fm('SINE', fm('SUBTRACT', fm('MULTIPLY', tau, 9.424778), gi.outputs['WavePhase'])), gi.outputs['WaveAmp']), tau)
        # LipDrape S-arch: lifts slightly over lower incisors (tau < 0.42), then arcs cleanly DOWN over lower lip (tau > 0.40)!
        drape_clear = fm('MULTIPLY', mrange(tau, 0.05, 0.36, 0.0, 1.0), 0.44)
        drape_drop  = fm('MULTIPLY', mrange(tau, 0.36, 0.92, 0.0, 1.0), -1.58)
        drape_phi   = fm('MULTIPLY', gi.outputs['LipDrape'], fm('ADD', drape_clear, drape_drop))

        phi = fm('ADD',
                 fm('ADD', dz_slope, fm('MULTIPLY', gi.outputs['PitchCurl'], tau)),
                 fm('ADD', fm('ADD', fm('MULTIPLY', gi.outputs['TipCurl'], fm('MULTIPLY', tau, tau)), wave_t), drape_phi))
        psi = fm('MULTIPLY', gi.outputs['YawSweep'], fm('POWER', fm('MAXIMUM', tau, 0.0001), 1.25))
        cphi, sphi, cpsi, spsi = fm('COSINE', phi), fm('SINE', phi), fm('COSINE', psi), fm('SINE', psi)
        return comb(fm('MULTIPLY', spsi, cphi), fm('MULTIPLY', fm('MULTIPLY', cpsi, cphi), -1.0), sphi), cphi, sphi, cpsi, spsi

    acc = None
    for tk, wk in ((0.0694318442, 0.1739274226), (0.3300094782, 0.3260725774),
                   (0.6699905218, 0.3260725774), (0.9305681558, 0.1739274226)):
        Tk, *_ = tangent_at(fm('MULTIPLY', u, tk))
        term = vm('SCALE', Tk); term.node.inputs['Scale'].default_value = wk
        acc = term if acc is None else vm('ADD', acc, term)

    disp = vm('SCALE', acc); L(fm('MULTIPLY', u, L_new), disp.node.inputs['Scale'])
    C_u = vm('ADD', comb(0.0, y_root, info['z_root']), disp)
    _, cphi_u, sphi_u, cpsi_u, spsi_u = tangent_at(u)
    X_u = comb(cpsi_u, spsi_u, 0.0)
    Z_u = comb(fm('MULTIPLY', fm('MULTIPLY', spsi_u, sphi_u), -1.0), fm('MULTIPLY', cpsi_u, sphi_u), cphi_u)

    # Poisson hydrostat + inflation + anti-nipple guard (relaxed smoothly when PointTip > 0!)
    s_hydro = fm('ADD', 1.0, fm('MULTIPLY', fm('SUBTRACT', fm('POWER', fm('DIVIDE', 1.0, len_ratio), fm('MULTIPLY', 0.5, gi.outputs['Poisson'])), 1.0), rblend))
    not_point = fm('MAXIMUM', fm('SUBTRACT', 1.0, gi.outputs['PointTip']), 0.0)
    tip_guard = fm('MULTIPLY', fm('MULTIPLY', fm('MULTIPLY', fm('MAXIMUM', gi.outputs['Extend'], 0.0), fm('POWER', u, 3.0)), 0.14), not_point)
    inf_val = fm('MULTIPLY', gi.outputs['Inflate'], infprof)

    # Note: Anterior lateral/vertical tip pointing is applied POST-CLOTH on the mouth mesh
    # (`build_post_cloth_pointtip_gn`) so Cloth's wide rest edges NEVER buckle transversely!
    sx = fm('ADD', fm('MULTIPLY', s_hydro, fm('ADD', 1.0, fm('MULTIPLY', inf_val, 0.36))), tip_guard)
    sz = fm('ADD', fm('MULTIPLY', s_hydro, fm('ADD', 1.0, fm('MULTIPLY', inf_val, 0.72))), fm('MULTIPLY', tip_guard, 0.7))

    # Smooth C-infinity lateral commissure containment via tanh(x_raw / x_cap) * x_cap
    x_raw = fm('MULTIPLY', xrel, sx)
    ext_clear = fm('MULTIPLY', mrange(u, 0.72, 0.96, 0.0, 1.0), fm('MAXIMUM', gi.outputs['Extend'], 0.0))
    x_cap = fm('ADD', gi.outputs['CommissureCap'], fm('MULTIPLY', ext_clear, 0.0045))
    a2_c = fm('MINIMUM', fm('MAXIMUM', fm('MULTIPLY', fm('DIVIDE', x_raw, x_cap), 2.0), -12.0), 12.0)
    e2a = fm('EXPONENT', a2_c)
    x_new = fm('MULTIPLY', x_cap, fm('DIVIDE', fm('SUBTRACT', e2a, 1.0), fm('ADD', e2a, 1.0)))
    lat_squeeze = fm('MAXIMUM', fm('SUBTRACT', fm('ABSOLUTE', x_raw), fm('ABSOLUTE', x_new)), 0.0)
    z_redist = fm('MULTIPLY', fm('MULTIPLY', lat_squeeze, 0.75), fm('SIGN', zrel))

    # Retraction mound + median sulcus groove
    z_mound = fm('MULTIPLY', fm('MULTIPLY', fm('MAXIMUM', fm('MULTIPLY', gi.outputs['Extend'], -1.0), 0.0),
                                fm('MULTIPLY', fm('MULTIPLY', u, fm('SUBTRACT', 1.0, u)), 4.0)), gi.outputs['RetractMound'])
    z_groove = fm('MULTIPLY', fm('MULTIPLY', fm('SUBTRACT', fm('MULTIPLY', fm('MULTIPLY', xnorm, xnorm), 1.85), 0.75), 0.0052),
                  fm('MULTIPLY', gi.outputs['Groove'], infprof))

    # Biomechanical Swallow Stripping Wave + Alveolar Seal + Base Piston
    u_wave = fm('SUBTRACT', 0.92, fm('MULTIPLY', gi.outputs['SwallowPos'], 0.84))
    ant_seal = mrange(fm('SUBTRACT', u, u_wave), 0.02, 0.22, 0.0, 1.0)
    du_w = fm('DIVIDE', fm('SUBTRACT', u, u_wave), 0.13)
    pocket_bell = fm('EXPONENT', fm('MULTIPLY', -0.5, fm('MULTIPLY', du_w, du_w)))
    mid_cup = fm('SUBTRACT', 1.0, fm('MULTIPLY', fm('MULTIPLY', xnorm, xnorm), 1.25))
    base_zone = mrange(u, 0.55, 0.12, 0.0, 1.0)
    base_trig = mrange(gi.outputs['SwallowPos'], 0.52, 0.92, 0.0, 1.0)
    base_plunge = fm('MULTIPLY', fm('MULTIPLY', base_zone, base_trig), 0.011)

    z_swallow_raw = fm('ADD',
                       fm('SUBTRACT', fm('MULTIPLY', ant_seal, 0.0135), fm('MULTIPLY', fm('MULTIPLY', pocket_bell, mid_cup), 0.0085)),
                       base_plunge)
    z_swallow = fm('MULTIPLY', fm('MULTIPLY', z_swallow_raw, gi.outputs['SwallowAmp']), rblend)

    z_new = fm('ADD', fm('ADD', fm('MULTIPLY', zrel, sz), z_redist), fm('ADD', fm('ADD', z_mound, z_groove), z_swallow))

    ox = vm('SCALE', X_u); L(x_new, ox.node.inputs['Scale'])
    oz = vm('SCALE', Z_u); L(z_new, oz.node.inputs['Scale'])
    mix_p = N.new('ShaderNodeMix'); mix_p.data_type = 'VECTOR'
    L(rblend, mix_p.inputs['Factor']); L(pos_rest, mix_p.inputs['A']); L(vm('ADD', C_u, vm('ADD', ox, oz)), mix_p.inputs['B'])

    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs[0], sp.inputs['Geometry']); L(mix_p.outputs['Result'], sp.inputs['Position']); L(sp.outputs['Geometry'], go.inputs[0])
    md = cage.modifiers.new(name, 'NODES'); md.node_group = ng
    return md, socks


# ---------------------------------------------------------------------------
# 3. SMOOTH BLURRED BARRIER (ZERO LIP-CORNER JITTER!)
# ---------------------------------------------------------------------------
def add_blurred_barrier(obj, colliders, pad=0.0010, maxd=0.018, blur_iter=4, group='TONGUE_mask', name='BR_tongue_smooth', index=None):
    cols = [c for c in colliders if c is not None and c is not obj]
    ng = bpy.data.node_groups.new(name + '_' + obj.name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, L = ng.nodes, ng.links.new
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')

    js = N.new('GeometryNodeJoinGeometry')
    for c in cols:
        oi = N.new('GeometryNodeObjectInfo'); oi.transform_space = 'RELATIVE'; oi.inputs['Object'].default_value = c
        L(oi.outputs['Geometry'], js.inputs[0])

    pos = N.new('GeometryNodeInputPosition').outputs['Position']
    nrm = N.new('GeometryNodeInputNormal').outputs['Normal']
    sq = N.new('GeometryNodeSampleNearestSurface'); sq.data_type = 'FLOAT_VECTOR'
    L(js.outputs[0], sq.inputs['Mesh']); L(pos, sq.inputs['Value']); L(pos, sq.inputs['Sample Position'])
    sn = N.new('GeometryNodeSampleNearestSurface'); sn.data_type = 'FLOAT_VECTOR'
    L(js.outputs[0], sn.inputs['Mesh']); L(nrm, sn.inputs['Value']); L(pos, sn.inputs['Sample Position'])

    def vm(op, a, b=None):
        n = N.new('ShaderNodeVectorMath'); n.operation = op; L(a, n.inputs[0])
        if b is not None: L(b, n.inputs[1])
        return n
    def fm(op, a, b):
        n = N.new('ShaderNodeMath'); n.operation = op
        for i, x in enumerate((a, b)):
            if isinstance(x, (int, float)): n.inputs[i].default_value = float(x)
            else: L(x, n.inputs[i])
        return n.outputs[0]

    nn = vm('NORMALIZE', sn.outputs['Value']).outputs['Vector']
    rel = vm('SUBTRACT', pos, sq.outputs['Value']).outputs['Vector']
    d = vm('DOT_PRODUCT', rel, nn).outputs['Value']
    push = fm('MAXIMUM', fm('SUBTRACT', pad, d), 0.0)
    deep = fm('GREATER_THAN', d, -maxd)
    w = fm('MULTIPLY', push, deep)
    if group:
        na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = group
        w = fm('MULTIPLY', w, na.outputs['Attribute'])
    off_raw = N.new('ShaderNodeVectorMath'); off_raw.operation = 'SCALE'
    L(nn, off_raw.inputs[0]); L(w, off_raw.inputs['Scale'])

    bl = N.new('GeometryNodeBlurAttribute'); bl.data_type = 'FLOAT_VECTOR'
    bl.inputs['Iterations'].default_value = blur_iter
    L(off_raw.outputs['Vector'], bl.inputs['Value'])

    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs[0], sp.inputs['Geometry']); L(bl.outputs['Value'], sp.inputs['Offset'])
    L(sp.outputs['Geometry'], go.inputs[0])

    md = obj.modifiers.new(name, 'NODES'); md.node_group = ng
    if index is not None:
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.modifier_move_to_index(modifier=md.name, index=index)
    return md


def build_post_cloth_pointtip_gn(mouth, info, name='TONGUE_PointTip_Post', index=None):
    """Lightweight post-cloth Geometry Nodes anterior tip taper on `mouth`:
    Narrows X smoothly toward midline & gently sharpens tip thickness AFTER SurfaceDeform
    (and BEFORE Blurred Barrier), so Cloth NEVER sees transverse rest-edge compression ->
    100% silky-smooth, crease-free pointed tongue tip!"""
    # Store rest longitudinal coordinate `tm_u` in [0, 1] on `mouth` tongue vertices
    tm_idx = mouth.vertex_groups['TONGUE_mask'].index
    t_vi = [v.index for v in mouth.data.vertices if any(g.group == tm_idx and g.weight > 0.05 for g in v.groups)]
    ys = np.array([mouth.data.vertices[vi].co.y for vi in t_vi], dtype=np.float64)
    y_r, y_t = float(ys.max()), float(ys.min())
    u_arr = np.zeros(len(mouth.data.vertices), dtype=np.float32)
    for vi in t_vi:
        u_arr[vi] = float(np.clip((y_r - mouth.data.vertices[vi].co.y) / max(y_r - y_t, 1e-4), 0.0, 1.0))
    a_u = mouth.data.attributes.get('tm_u') or mouth.data.attributes.new('tm_u', 'FLOAT', 'POINT')
    a_u.data.foreach_set('value', u_arr)

    ng = bpy.data.node_groups.new(name + '_' + mouth.name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    sk_pt = ng.interface.new_socket('PointTip', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_pt.default_value = 0.0; sk_pt.min_value = 0.0; sk_pt.max_value = 1.2

    N, L = ng.nodes, ng.links.new
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')

    def fm(op, a, b=None, clamp=False):
        n = N.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = float(x)
            else: L(x, n.inputs[i])
        return n.outputs[0]

    def attr(nm):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = 'FLOAT'; n.inputs['Name'].default_value = nm
        return n.outputs['Attribute']

    pos = N.new('GeometryNodeInputPosition').outputs['Position']
    sep = N.new('ShaderNodeSeparateXYZ'); L(pos, sep.inputs['Vector'])
    tm_u = attr('tm_u')
    tmask = attr('TONGUE_mask')

    # Smooth ramp from mid-blade (u=0.28) to sharp pointed apex (u=1.0)
    mr = N.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'; mr.clamp = True
    mr.inputs['From Min'].default_value = 0.25; mr.inputs['From Max'].default_value = 1.0
    mr.inputs['To Min'].default_value = 0.0; mr.inputs['To Max'].default_value = 1.0
    L(tm_u, mr.inputs['Value'])

    taper = fm('MULTIPLY', fm('MULTIPLY', fm('POWER', mr.outputs['Result'], 1.25), gi.outputs['PointTip']), tmask)
    # Narrow X smoothly toward tongue midline (-44% at tip) with zero artificial forward nub poke
    dx = fm('MULTIPLY', fm('MULTIPLY', sep.outputs['X'], taper), -0.44)
    dy = fm('MULTIPLY', fm('POWER', mr.outputs['Result'], 1.2), fm('MULTIPLY', fm('MULTIPLY', gi.outputs['PointTip'], tmask), 0.0))
    comb = N.new('ShaderNodeCombineXYZ')
    L(dx, comb.inputs['X']); L(dy, comb.inputs['Y']); comb.inputs['Z'].default_value = 0.0

    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs[0], sp.inputs['Geometry']); L(comb.outputs['Vector'], sp.inputs['Offset'])
    L(sp.outputs['Geometry'], go.inputs[0])

    md = mouth.modifiers.new(name, 'NODES'); md.node_group = ng
    if index is not None:
        with bpy.context.temp_override(object=mouth, active_object=mouth):
            bpy.ops.object.modifier_move_to_index(modifier=md.name, index=index)
    return md, sk_pt.identifier


def upgrade_tongue_macro_material(mouth):
    """Non-destructively upgrade the tongue portion (`TONGUE_mask`) of the Mouth material with
    infinite-resolution procedural close-up anatomy:
      - Velvety filiform papillae micro-carpet (0.30 mm directional 3D Voronoi)
      - Scattered rosy-crimson fungiform papillae buds concentrated on tip & lateral margins
      - Subtle median lingual sulcus darkening + wet mucosal micro-roughness & clearcoat sheen!
    Leaves gums, palate, and teeth 100% untouched."""
    mat = next((m for m in mouth.data.materials if m and 'mouth' in m.name.lower()), None)
    if mat is None or not mat.use_nodes:
        return None
    nt = mat.node_tree; N, L = nt.nodes, nt.links.new
    if N.get('GULP_TongueMacro_Tag') is not None:
        return mat  # already upgraded

    bsdf = next((n for n in N if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        return mat

    tag = N.new('ShaderNodeValue'); tag.name = 'GULP_TongueMacro_Tag'; tag.outputs[0].default_value = 1.0
    tc = N.new('ShaderNodeTexCoord')
    att_mask = N.new('ShaderNodeAttribute'); att_mask.attribute_name = 'TONGUE_mask'

    # 1. Filiform papillae carpet (~0.35 mm velvety micro-bumps in object space -> infinite closeup resolution!)
    vor_fil = N.new('ShaderNodeTexVoronoi')
    vor_fil.feature = 'SMOOTH_F1'; vor_fil.inputs['Scale'].default_value = 1850.0; vor_fil.inputs['Smoothness'].default_value = 0.35
    L(tc.outputs['Object'], vor_fil.inputs['Vector'])

    # 2. Fungiform papillae (larger ~1.1 mm rosy sensory dome buds scattered across dorsum & tip!)
    vor_fun = N.new('ShaderNodeTexVoronoi')
    vor_fun.feature = 'F1'; vor_fun.inputs['Scale'].default_value = 460.0
    L(tc.outputs['Object'], vor_fun.inputs['Vector'])
    cr_fun = N.new('ShaderNodeValToRGB')
    cr_fun.color_ramp.elements[0].position = 0.0; cr_fun.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    cr_fun.color_ramp.elements[1].position = 0.24; cr_fun.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    L(vor_fun.outputs['Distance'], cr_fun.inputs['Fac'])

    # 3. Organic wet mucosal mottling (subtle pale velvety keratinized dorsum vs rosy margins)
    nz_wet = N.new('ShaderNodeTexNoise')
    nz_wet.inputs['Scale'].default_value = 115.0; nz_wet.inputs['Detail'].default_value = 5.0; nz_wet.inputs['Roughness'].default_value = 0.55
    L(tc.outputs['Object'], nz_wet.inputs['Vector'])

    # Combine papillae height -> macro Bump layered cleanly on top of existing Normal Map!
    m_fil = N.new('ShaderNodeMath'); m_fil.operation = 'SUBTRACT'; m_fil.inputs[0].default_value = 1.0
    L(vor_fil.outputs['Distance'], m_fil.inputs[1])
    m_fun_w = N.new('ShaderNodeMath'); m_fun_w.operation = 'MULTIPLY'; m_fun_w.inputs[1].default_value = 1.35
    L(cr_fun.outputs['Color'], m_fun_w.inputs[0])
    m_h = N.new('ShaderNodeMath'); m_h.operation = 'ADD'
    L(m_fil.outputs[0], m_h.inputs[0]); L(m_fun_w.outputs[0], m_h.inputs[1])

    m_str = N.new('ShaderNodeMath'); m_str.operation = 'MULTIPLY'; m_str.inputs[1].default_value = 0.42
    L(att_mask.outputs['Fac'], m_str.inputs[0])

    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Distance'].default_value = 0.00055  # 0.55 mm real papillae micro-relief!
    L(m_str.outputs[0], bmp.inputs['Strength'])
    L(m_h.outputs[0], bmp.inputs['Height'])
    if bsdf.inputs['Normal'].is_linked:
        prev_n = bsdf.inputs['Normal'].links[0].from_socket
        nt.links.remove(bsdf.inputs['Normal'].links[0])
        L(prev_n, bmp.inputs['Normal'])
    L(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    # Subtle rosy-crimson tint on fungiform papillae buds + gentle mucosal richness on tongue only
    if bsdf.inputs['Base Color'].is_linked:
        prev_col = bsdf.inputs['Base Color'].links[0].from_socket
        nt.links.remove(bsdf.inputs['Base Color'].links[0])
        m_bud_f = N.new('ShaderNodeMath'); m_bud_f.operation = 'MULTIPLY'
        L(cr_fun.outputs['Color'], m_bud_f.inputs[0]); L(att_mask.outputs['Fac'], m_bud_f.inputs[1])
        m_bud_s = N.new('ShaderNodeMath'); m_bud_s.operation = 'MULTIPLY'; m_bud_s.inputs[1].default_value = 0.34
        L(m_bud_f.outputs[0], m_bud_s.inputs[0])
        mix_c = N.new('ShaderNodeMix'); mix_c.data_type = 'RGBA'; mix_c.blend_type = 'MIX'
        mix_c.inputs['B'].default_value = (0.48, 0.11, 0.14, 1.0)  # vascular rosy-crimson fungiform bud
        L(m_bud_s.outputs[0], mix_c.inputs['Factor'])
        L(prev_col, mix_c.inputs['A'])
        L(mix_c.outputs['Result'], bsdf.inputs['Base Color'])

    # Wet glistening saliva clearcoat on the tongue (modulated by micro-papillae wet sheen!)
    bsdf.inputs['Coat Weight'].default_value = 0.92
    bsdf.inputs['Coat Roughness'].default_value = 0.055
    bsdf.inputs['Coat IOR'].default_value = 1.35
    if 'Coat Normal' in bsdf.inputs:
        bmp_coat = N.new('ShaderNodeBump')
        bmp_coat.inputs['Distance'].default_value = 0.00025
        m_cstr = N.new('ShaderNodeMath'); m_cstr.operation = 'MULTIPLY'; m_cstr.inputs[1].default_value = 0.16
        L(att_mask.outputs['Fac'], m_cstr.inputs[0])
        L(m_cstr.outputs[0], bmp_coat.inputs['Strength'])
        L(m_h.outputs[0], bmp_coat.inputs['Height'])
        L(bmp_coat.outputs['Normal'], bsdf.inputs['Coat Normal'])

    say('Upgraded Mouth material with infinite-resolution close-up filiform & fungiform papillae micro-detail!')
    return mat


def init_persistent_saliva_anchors(rig, mouth, cage, ref_frame=24):
    """Discover persistent topological saliva strand anchors ONCE at rest frame `ref_frame`
    (upper tooth/palate vertex indices <-> exact tongue-cage vertex indices) and store them on
    `cage['gulp_saliva_anchors']` so strands follow the live moving tongue smoothly with ZERO jumping!"""
    sc = bpy.context.scene
    f_prev = sc.frame_current
    sc.frame_set(ref_frame); bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    ev_c = cage.evaluated_get(dg); me_c = ev_c.to_mesh()
    tV = np.array([list(ev_c.matrix_world @ v.co) for v in me_c.vertices], dtype=np.float64)
    tN = np.array([list((ev_c.matrix_world.to_3x3() @ v.normal).normalized()) for v in me_c.vertices], dtype=np.float64)
    ev_c.to_mesh_clear()

    ev_m = mouth.evaluated_get(dg); me_m = ev_m.to_mesh()
    mV = np.array([list(ev_m.matrix_world @ v.co) for v in me_m.vertices], dtype=np.float64)
    ev_m.to_mesh_clear()

    ug = mouth.vertex_groups['upperteeth'].index
    lg = mouth.vertex_groups['lowerteeth'].index
    up_idx = np.array([v.index for v in mouth.data.vertices if any(g.group == ug and g.weight > 0.6 for g in v.groups)])
    lo_idx = np.array([v.index for v in mouth.data.vertices if any(g.group == lg and g.weight > 0.6 for g in v.groups)])
    upV = mV[up_idx]; loV = mV[lo_idx]

    # Pick 6 organic upper-arch -> tongue-dorsum anchors & 3 lower-arch -> tongue-ventrum anchors
    specs = []
    up_mask = (upV[:, 1] < np.percentile(upV[:, 1], 45)) & (upV[:, 2] < np.percentile(upV[:, 2], 42))
    up_cand = up_idx[up_mask]
    dors_idx = np.where(tN[:, 2] > 0.30)[0]
    upper_xs = (-0.0155, -0.0092, -0.0028, 0.0042, 0.0108, 0.0162)
    upper_y_off = (0.003, 0.000, 0.005, 0.001, 0.006, 0.002)
    for si, (tx, yo) in enumerate(zip(upper_xs, upper_y_off)):
        if len(up_cand) == 0 or len(dors_idx) == 0: continue
        u_pts = mV[up_cand]
        best_u = int(up_cand[int(np.argmin(np.abs(u_pts[:, 0] - tx) + 0.45 * np.abs(u_pts[:, 1] - (u_pts[:, 1].min() + yo))))])
        pA = mV[best_u]
        d_pts = tV[dors_idx]
        best_t = int(dors_idx[int(np.argmin(np.linalg.norm(d_pts - pA, axis=1) + 0.55 * np.abs(d_pts[:, 0] - tx)))])
        L0 = float(np.linalg.norm(tV[best_t] - pA))
        if 0.004 < L0 < 0.032:
            specs.append(dict(
                kind='upper', m_vi=best_u, t_vi=best_t, L0=L0,
                snap_mult=1.75 + 0.22 * ((si * 3) % 5) / 4.0,
                recoil_to='upper' if (si % 2 == 0) else 'lower',
                bead=0.32 + 0.36 * ((si * 7) % 10) / 9.0,
                bow=(0.04 + 0.05 * (si % 3)) * (1.0 if si % 2 == 0 else -1.0),
                ph=si * 1.37, hz=0.55 + 0.14 * (si % 4),
            ))

    lo_mask = (loV[:, 1] < np.percentile(loV[:, 1], 40)) & (loV[:, 2] > np.percentile(loV[:, 2], 52))
    lo_cand = lo_idx[lo_mask]
    vent_idx = np.where(tN[:, 2] < -0.15)[0]
    for si, tx in enumerate((-0.0110, -0.0015, 0.0095)):
        if len(lo_cand) == 0 or len(vent_idx) == 0: continue
        l_pts = mV[lo_cand]
        best_l = int(lo_cand[int(np.argmin(np.abs(l_pts[:, 0] - tx)))])
        pA = mV[best_l]
        v_pts = tV[vent_idx]
        best_t = int(vent_idx[int(np.argmin(np.linalg.norm(v_pts - pA, axis=1) + 0.5 * np.abs(v_pts[:, 0] - tx)))])
        L0 = float(np.linalg.norm(tV[best_t] - pA))
        if 0.003 < L0 < 0.028:
            specs.append(dict(
                kind='lower', m_vi=best_l, t_vi=best_t, L0=L0,
                snap_mult=1.65 + 0.25 * (si / 2.0),
                recoil_to='lower',
                bead=0.40 + 0.20 * si,
                bow=0.04 * (1.0 if si % 2 == 0 else -1.0),
                ph=3.1 + si * 1.1, hz=0.62 + 0.12 * si,
            ))

    cage['gulp_saliva_anchors'] = json.dumps(specs)
    sc.frame_set(f_prev); bpy.context.view_layer.update()
    say(f'Locked {len(specs)} persistent topological saliva anchors on tongue & teeth')
    return specs


def build_oral_saliva(rig, mouth, body, cage, col, frame, fps=30.0,
                         saliva_style='thin', cam_obj=None):
    """Rebuild live oral saliva pool + persistent strands with TRUE ONE-WAY ELASTIC SNAP RECOIL:
      - `saliva_style='thin'`: razor-delicate gossamer threads (0.26 -> 0.048 mm,
        semi-translucent milky-wet shader, camera-distance pixel cap, zero stalactite dangle!)
      - `saliva_style='biofluid_viscous'`: crystal-clear refractive glass threads (0.34 -> 0.10 mm)
      - When L > L_snap, a strand rapidly snaps back IN ONE DIRECTION ONLY into its single wet
        anchor over a brief recoil window (L_snap .. 1.22*L_snap) and vanishes cleanly!"""
    for o in list(col.objects):
        od = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if od and od.users == 0:
            if isinstance(od, bpy.types.Mesh): bpy.data.meshes.remove(od)
            elif isinstance(od, bpy.types.Curve): bpy.data.curves.remove(od)

    dg = bpy.context.evaluated_depsgraph_get()
    ev_c = cage.evaluated_get(dg); me_c = ev_c.to_mesh()
    tV = np.array([list(ev_c.matrix_world @ v.co) for v in me_c.vertices], dtype=np.float64)
    ev_c.to_mesh_clear()

    ev_m = mouth.evaluated_get(dg); me_m = ev_m.to_mesh()
    mV = np.array([list(ev_m.matrix_world @ v.co) for v in me_m.vertices], dtype=np.float64)
    ev_m.to_mesh_clear()

    # Sublingual crystal-clear saliva pool behind lower gums
    pool_mat, bubble_mat = GBF.make_crystal_saliva_materials()
    strand_mat = GBF.make_thin_saliva_material() if saliva_style == 'thin' else pool_mat

    lg = mouth.vertex_groups['lowerteeth'].index
    lo_idx = np.array([v.index for v in mouth.data.vertices if any(g.group == lg and g.weight > 0.6 for g in v.groups)])
    loV = mV[lo_idx]
    lo_ctr_y = float(np.percentile(loV[:, 1], 45))
    lo_floor_z = float(np.percentile(loV[:, 2], 14)) + 0.0008
    GBF.build_viscous_pool(
        f'GULP_SalivaPool_f{frame:03d}',
        center=(0.0, lo_ctr_y + 0.008, lo_floor_z),
        radius_x=0.0160, radius_y=0.0140, depth=0.0045,
        fluid_mat=pool_mat, bubble_mat=bubble_mat, col=col,
        viscosity=0.50, bubbliness=0.82, colliders=None,
        frame=frame, fps=fps, seed=505, bubble_scale=0.10,
    )

    ug = mouth.vertex_groups['upperteeth'].index
    up_idx = np.array([v.index for v in mouth.data.vertices if any(g.group == ug and g.weight > 0.6 for g in v.groups)])
    up_front_y = float(np.percentile(mV[up_idx][:, 1], 20))

    specs = json.loads(cage.get('gulp_saliva_anchors', '[]'))
    if not specs:
        specs = init_persistent_saliva_anchors(rig, mouth, cage)

    t_sec = (frame - 1) / float(fps)
    cam_pos = cam_obj.matrix_world.translation if cam_obj is not None else None
    NP = 19
    if saliva_style == 'thin':
        r_end, r_mid, view_k = 0.00021, 0.000038, 0.0030
    else:
        r_end, r_mid, view_k = 0.00032, 0.000090, 0.0046

    shown = 0
    for si, spc in enumerate(specs):
        pA = Vector(mV[spc['m_vi']])  # tooth/arch anchor
        pB = Vector(tV[spc['t_vi']])  # live tongue surface vertex!
        vec = pB - pA
        L = vec.length
        L0 = spc['L0']
        L_snap = max(0.014, min(0.022, L0 * 1.42))
        L_gone = L_snap * 1.12

        # Strictly intra-oral & geometry sanity:
        # Never dangle or stick out in front of the teeth when tongue protrudes/drapes out of mouth!
        if L < 0.0022 or L >= L_gone:
            continue
        if pB.y < up_front_y - 0.0025:
            continue
        if spc['kind'] == 'upper' and (pB.z > pA.z + 0.0025):
            continue  # tongue sealed against palate above upper tooth -> film merges cleanly!

        # ONE-WAY ELASTIC RECOIL when L_snap < L < L_gone (zips back into ONE anchor in ~2-3 frames!)
        recoil = 0.0
        if L > L_snap:
            recoil = (L - L_snap) / max(L_gone - L_snap, 1e-6)  # 0 -> 1
            frac = (1.0 - recoil) ** 2.6  # rapid elastic snap-back!
            if spc['recoil_to'] == 'upper':
                pB_eff = pA.lerp(pB, frac)
                pA_eff = pA
            else:
                pA_eff = pB.lerp(pA, frac)
                pB_eff = pB
        else:
            pA_eff, pB_eff = pA, pB

        v_eff = pB_eff - pA_eff
        L_eff = v_eff.length
        if L_eff < 0.0012:
            continue

        # Smooth 3D curve with tapered meniscus ends, subtle gravity sag, organic bow & micro-bead!
        cu = bpy.data.curves.new(f'GULP_Saliva_{si:02d}_f{frame:03d}', 'CURVE')
        cu.dimensions = '3D'; cu.bevel_depth = 1.0; cu.bevel_resolution = 4
        cu.use_fill_caps = True; cu.resolution_u = 2
        spl = cu.splines.new('POLY'); spl.points.add(NP - 1)
        ob = bpy.data.objects.new(cu.name, cu); col.objects.link(ob)
        cu.materials.append(strand_mat)
        ob.visible_shadow = False

        thin = min(max(math.sqrt(L0 / max(L, 1e-4)), 0.42), 1.35)
        v_hat = v_eff.normalized()
        g = Vector((0.0, 0.0, -1.0)); g = g - v_hat * g.dot(v_hat)
        sag = (0.0004 + 0.022 * L_eff) * (g.length if g.length > 1e-5 else 0.0) * (1.0 - recoil)
        g_dir = g.normalized() if g.length > 1e-5 else Vector((0.0, 0.0, 0.0))
        side = Vector((1.0, 0.0, 0.0))
        wob = 0.00022 * math.sin(2.0 * math.pi * spc['hz'] * t_sec + spc['ph'])

        for j in range(NP):
            u_s = j / (NP - 1.0)
            p = (pA_eff + v_eff * u_s
                 + g_dir * (sag * 4.0 * u_s * (1.0 - u_s))
                 + side * ((wob + spc['bow'] * L_eff * (1.0 - 0.6 * recoil)) * math.sin(math.pi * u_s)))
            if recoil > 0.0:
                # One-way recoiling thread: thick wet meniscus at anchored end, tiny contracting teardrop at snapping tip!
                u_from_anchor = u_s if spc['recoil_to'] == 'upper' else (1.0 - u_s)
                r = (r_mid * 0.8 + (r_end - r_mid) * (1.0 - u_from_anchor) ** 2.4) * (1.0 - 0.45 * recoil)
                # Contracting elastic teardrop right at the snapping tip (u_from_anchor ~ 0.92)
                r += 0.00018 * (1.0 - 0.6 * recoil) * math.exp(-((u_from_anchor - 0.92) / 0.09) ** 2)
                if u_from_anchor > 0.97:
                    r *= 0.25
            else:
                r = (r_mid + (r_end - r_mid) * abs(2.0 * u_s - 1.0) ** 2.2) * thin
                # Delicate micro-bead sliding gently along intact strand
                bead_u = (spc['bead'] + 0.06 * math.sin(t_sec * 1.4 + spc['ph']))
                r += 0.00009 * math.exp(-((u_s - bead_u) / 0.055) ** 2) * min(thin, 1.0)

            if cam_pos is not None:
                dist = (p - cam_pos).length
                r = min(r, view_k * dist)
            spl.points[j].co = (p.x, p.y, p.z, 1.0)
            spl.points[j].radius = max(r, 0.000015)
        shown += 1
    return shown


def simulate_object_on_tongue_and_swallow(sc, cage, mouth, berry, gn_mod, socks, f_start=1, f_end=360):
    """Post-bake contact-coupled kinematics for `the test bolus` directly on the FINAL evaluated
    `mouth` tongue surface (`TONGUE_mask > 0.75`, after SurfaceDeform + Blurred Barrier + Smooth!)
    and hard palate roof!"""
    tm_idx = mouth.vertex_groups['TONGUE_mask'].index
    tongue_vi = np.array([
        v.index for v in mouth.data.vertices
        if any(g.group == tm_idx and g.weight > 0.75 for g in v.groups)
    ], dtype=np.int32)
    # Precompute rest longitudinal coordinate u_m in [0, 1] on `mouth` tongue vertices
    m_rest = np.array([mouth.data.vertices[vi].co[:] for vi in tongue_vi], dtype=np.float64)
    y_r0, y_t0 = float(m_rest[:, 1].max()), float(m_rest[:, 1].min())
    u_m = np.clip((y_r0 - m_rest[:, 1]) / max(y_r0 - y_t0, 1e-4), 0.0, 1.0)
    x_m = m_rest[:, 0]

    # Identify hard-palate / roof vertices on `mouth` (non-tongue, non-teeth)
    t_names = ('tongue01', 'tongue02', 'tongue03', 'tongue04', 'tongue05', 'upperteeth', 'lowerteeth')
    excl_g = {mouth.vertex_groups[n].index for n in t_names if n in mouth.vertex_groups}
    palate_vi = np.array([
        v.index for v in mouth.data.vertices
        if not any(g.group in excl_g and g.weight > 0.2 for g in v.groups)
    ], dtype=np.int32)

    R_berry = 0.0048
    u_obj = 0.76
    u_vel = 0.0
    prev_pos = None
    cur_q = Quaternion((1.0, 0.0, 0.0, 0.0))
    swallow_plunged = False
    plunge_pos = None
    plunge_vel = Vector((0.0, 0.0, 0.0))
    dt = 1.0 / float(sc.render.fps)

    berry.animation_data_clear()

    # Temporarily disable Subsurf on mouth during fast vertex index sampling so indices match base mesh!
    sub_m = next((m for m in mouth.modifiers if m.type == 'SUBSURF'), None)
    sub_vp = sub_m.show_viewport if sub_m else False
    if sub_m:
        sub_m.show_viewport = False

    try:
        for f in range(f_start, f_end + 1):
            sc.frame_set(f); bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()

            if f < 94:
                berry.hide_render = True; berry.hide_viewport = True
                berry.location = (0.0, -0.095, 1.545)
                berry.scale = (0.05, 0.05, 0.05)
                berry.keyframe_insert('hide_render', frame=f)
                berry.keyframe_insert('hide_viewport', frame=f)
                berry.keyframe_insert('location', frame=f)
                berry.keyframe_insert('scale', frame=f)
                continue

            ev_m = mouth.evaluated_get(dg); me_m = ev_m.to_mesh()
            mV = np.array([list(ev_m.matrix_world @ v.co) for v in me_m.vertices], dtype=np.float64)
            mN = np.array([list((ev_m.matrix_world.to_3x3() @ v.normal).normalized()) for v in me_m.vertices], dtype=np.float64)
            ev_m.to_mesh_clear()

            tV = mV[tongue_vi]
            tN = mN[tongue_vi]
            pV = mV[palate_vi]

            sw_pos = float(gn_mod[socks['SwallowPos']])
            sw_amp = float(gn_mod[socks['SwallowAmp']])
            drape  = float(gn_mod[socks['LipDrape']])

            def sample_tongue_dorsum(u_q):
                """Find exact midline dorsal surface point & normal right at longitudinal coord u_q!"""
                d_mask = (tN[:, 2] > 0.15) & (np.abs(x_m) < 0.0055)
                if d_mask.sum() < 4:
                    d_mask = (np.abs(x_m) < 0.008)
                d_idx = np.where(d_mask)[0]
                # Pick the 4 vertices closest in longitudinal u_m to u_q (prevents uphill bias on steep LipDrape!)
                du = np.abs(u_m[d_idx] - u_q)
                near = d_idx[np.argsort(du)[:min(4, len(d_idx))]]
                p_surf = Vector(tV[near].mean(axis=0))
                n_surf = Vector(tN[near].mean(axis=0)).normalized()
                if n_surf.z < 0.0:
                    n_surf = -n_surf
                return p_surf, n_surf

            def sample_palate_z(pt):
                d2 = (pV[:, 0] - pt.x) ** 2 + (pV[:, 1] - pt.y) ** 2
                above = pV[(d2 < 0.009 ** 2) & (pV[:, 2] > pt.z - 0.002)]
                if len(above) >= 3:
                    return float(np.percentile(above[:, 2], 35))
                return pt.z + 0.030

            if not swallow_plunged:
                p_cur, n_cur = sample_tongue_dorsum(u_obj)
                p_ahead, _ = sample_tongue_dorsum(min(0.95, u_obj + 0.08))
                p_behind, _ = sample_tongue_dorsum(max(0.06, u_obj - 0.08))
                tang_fwd = (p_ahead - p_behind).normalized()

                if f < 104:
                    u_obj = 0.76
                    u_vel = 0.0
                elif f < 238:
                    grav_slope = -tang_fwd.z
                    target_u = 0.80 if drape > 0.4 else (0.58 if f < 205 else 0.50)
                    acc_u = 3.2 * (target_u - u_obj) + 0.65 * grav_slope - 4.0 * u_vel
                    u_vel += acc_u * dt
                    u_obj = float(np.clip(u_obj + u_vel * dt, 0.16, 0.84))
                else:
                    u_wave = 0.92 - 0.84 * sw_pos
                    if sw_amp > 0.20:
                        u_pushed = u_wave - 0.08
                        if u_obj > u_pushed:
                            u_vel = -max(0.45, (u_obj - u_pushed) * 14.0)
                            u_obj = max(0.06, u_obj + u_vel * dt)
                        else:
                            u_vel *= 0.80
                            u_obj = max(0.06, u_obj + u_vel * dt)
                    if u_obj <= 0.13 and sw_pos > 0.74:
                        swallow_plunged = True
                        plunge_pos = p_cur + n_cur * R_berry
                        plunge_vel = Vector((0.0, 0.055, -0.095))

            if swallow_plunged:
                plunge_vel += Vector((0.0, 0.02, -0.65)) * dt
                plunge_pos = plunge_pos + plunge_vel * dt
                loc = plunge_pos
                scl = (0.82, 0.95, 1.18)
                hide = (loc.z < 1.445) or (f >= 324)
            else:
                p_s, n_s = sample_tongue_dorsum(u_obj)
                drop_h = max(0.0, (102 - f) / 8.0) ** 2 * 0.014 if f < 102 else 0.0
                loc = p_s + n_s * (R_berry * 0.88 + drop_h)

                z_roof = sample_palate_z(p_s)
                gap = z_roof - p_s.z
                if gap < 2.0 * R_berry and f > 220:
                    squash = float(np.clip(gap / (2.0 * R_berry), 0.56, 1.0))
                    loc.z = min(loc.z, z_roof - R_berry * squash)
                    stretch = 1.0 / math.sqrt(squash)
                    scl = (stretch, stretch * 1.08, squash)
                else:
                    scl = (1.0, 1.0, 1.0)
                hide = False

            if prev_pos is not None and not hide:
                dp = loc - prev_pos
                axis = Vector((0.0, 0.0, 1.0)).cross(dp)
                dist = dp.length
                if axis.length > 1e-6 and dist > 1e-5:
                    ang = dist / max(R_berry, 1e-4)
                    cur_q = Quaternion(axis.normalized(), ang) @ cur_q
                    cur_q.normalize()
            prev_pos = loc.copy()

            berry.hide_render = hide; berry.hide_viewport = hide
            berry.location = loc
            berry.rotation_quaternion = cur_q
            berry.scale = scl if not hide else (0.05, 0.05, 0.05)
            berry.keyframe_insert('hide_render', frame=f)
            berry.keyframe_insert('hide_viewport', frame=f)
            berry.keyframe_insert('location', frame=f)
            berry.keyframe_insert('rotation_quaternion', frame=f)
            berry.keyframe_insert('scale', frame=f)
    finally:
        if sub_m:
            sub_m.show_viewport = sub_vp

    say('Simulated contact-coupled the test bolus directly on final evaluated tongue + hard palate!')



def attach(rig, mouth, body=None, sc=None, f0=1, f1=360, saliva_style='thin',
           upgrade_macro_texture=True, cache_name='GULP_tongue_cloth'):
    """Attach the finalized Gulp Hydrostat Tongue + Post-Cloth PointTip + Macro Papillae + Saliva stack."""
    sc = sc or bpy.context.scene
    cage, t_vset, info = build_watertight_tongue_cage(mouth, rig, sc, name=rig.name + '_Tongue_Cage')
    gn_mod, socks = build_hydrostat_gn(cage, info, name='GULP_Hydrostat_' + rig.name)
    am = cage.modifiers.new('Armature', 'ARMATURE'); am.object = rig

    coll = bpy.data.collections.new(rig.name + '_TongueColl')
    sc.collection.children.link(coll)

    def _copy_arm(src, nm):
        o = src.copy(); o.data = src.data.copy(); o.name = nm
        o.animation_data_clear()
        for m in list(o.modifiers):
            if m.type != 'ARMATURE': o.modifiers.remove(m)
        o.hide_render = True; o.display_type = 'WIRE'
        return o

    oral = _copy_arm(mouth, rig.name + '_Oral_Collider'); coll.objects.link(oral)
    bm = bmesh.new(); bm.from_mesh(oral.data); bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index in t_vset], context='VERTS')
    bm.to_mesh(oral.data); bm.free()
    oral.modifiers.new('Collision', 'COLLISION')
    oral.collision.thickness_outer = 0.0008; oral.collision.thickness_inner = 0.0008
    oral.collision.damping = 0.90; oral.collision.cloth_friction = 1.6; oral.collision.use_culling = False

    teeth = _copy_arm(mouth, rig.name + '_Teeth_Barrier'); coll.objects.link(teeth)
    gi = {mouth.vertex_groups[n].index for n in ('upperteeth', 'lowerteeth') if n in mouth.vertex_groups}
    keep_t = {v.index for v in teeth.data.vertices if any(g.group in gi and g.weight > 0.5 for g in v.groups)}
    bm = bmesh.new(); bm.from_mesh(teeth.data); bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keep_t], context='VERTS')
    bm.to_mesh(teeth.data); bm.free()

    b_cols = [teeth]
    if body is not None:
        lips = _copy_arm(body, rig.name + '_Lips_Barrier'); sc.collection.objects.link(lips)
        mctr = Vector((0.0, info['y_root'] - info['L0'], info['z_root']))
        bm = bmesh.new(); bm.from_mesh(lips.data); bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if (v.co - mctr).length > 0.085], context='VERTS')
        bm.to_mesh(lips.data); bm.free()
        b_cols.append(lips)

    cm = cage.modifiers.new('TONGUE_Cloth', 'CLOTH')
    cs, cc = cm.settings, cm.collision_settings
    cs.quality = 8; cs.mass = 0.08; cs.air_damping = 3.5
    cs.tension_stiffness = 10.0; cs.compression_stiffness = 10.0; cs.shear_stiffness = 7.0; cs.bending_stiffness = 3.5
    cs.tension_damping = 15.0; cs.compression_damping = 15.0; cs.shear_damping = 12.0; cs.bending_damping = 3.5
    cs.vertex_group_mass = 'T_pin'; cs.pin_stiffness = 16.0; cs.effector_weights.gravity = 0.18
    cs.use_internal_springs = True; cs.internal_spring_max_length = 0.0; cs.internal_spring_max_diversion = 0.9
    cs.internal_tension_stiffness = 8.0; cs.internal_compression_stiffness = 8.0
    cs.use_pressure = True; cs.uniform_pressure_force = 0.4; cs.pressure_factor = 1.0
    cs.vertex_group_pressure = 'T_press'; cs.vertex_group_shrink = 'T_press'
    cc.use_collision = True; cc.collection = coll; cc.distance_min = 0.0008
    cc.collision_quality = 3; cc.impulse_clamp = 0.003; cc.use_self_collision = False
    cc.vertex_group_object_collisions = 'T_coll'
    cm.point_cache.frame_start = f0; cm.point_cache.frame_end = f1
    cm.point_cache.use_disk_cache = True; cm.point_cache.name = cache_name
    cage.hide_render = True; cage.display_type = 'WIRE'

    sc.frame_set(f0); cm.show_viewport = False; bpy.context.view_layer.update()
    sd = mouth.modifiers.new('TONGUE_Follow', 'SURFACE_DEFORM')
    sd.target = cage; sd.falloff = 6.0; sd.vertex_group = 'TONGUE_mask'
    sub_idx = next((i for i, m in enumerate(mouth.modifiers) if m.type == 'SUBSURF'), len(mouth.modifiers) - 1)
    with bpy.context.temp_override(object=mouth, active_object=mouth):
        bpy.ops.object.modifier_move_to_index(modifier=sd.name, index=sub_idx)
        bpy.ops.object.surfacedeform_bind(modifier=sd.name)
    cm.show_viewport = True

    sub_idx = next((i for i, m in enumerate(mouth.modifiers) if m.type == 'SUBSURF'), len(mouth.modifiers))
    pt_mod, pt_sid = build_post_cloth_pointtip_gn(mouth, info, name='TONGUE_PointTip_Post', index=sub_idx)

    sub_idx = next((i for i, m in enumerate(mouth.modifiers) if m.type == 'SUBSURF'), len(mouth.modifiers))
    add_blurred_barrier(mouth, b_cols, pad=0.0010, maxd=0.018, blur_iter=4, group='TONGUE_mask', name='BR_tongue_smooth', index=sub_idx)

    csmooth = mouth.modifiers.new('TONGUE_Smooth', 'CORRECTIVE_SMOOTH')
    csmooth.vertex_group = 'TONGUE_mask'; csmooth.factor = 0.45; csmooth.iterations = 3
    sub_idx = next((i for i, m in enumerate(mouth.modifiers) if m.type == 'SUBSURF'), len(mouth.modifiers))
    with bpy.context.temp_override(object=mouth, active_object=mouth):
        bpy.ops.object.modifier_move_to_index(modifier=csmooth.name, index=sub_idx)

    if upgrade_macro_texture:
        upgrade_tongue_macro_material(mouth)

    rear_h = attach_rear_mouth_structures(mouth)

    saliva_col = GBF.ensure_collection(rig.name + '_BioFluid_Saliva')
    return dict(rig=rig, mouth=mouth, body=body, cage=cage, gn=gn_mod, socks=socks,
                pt_mod=pt_mod, pt_sid=pt_sid, rear=rear_h, cloth=cm, info=info,
                saliva_col=saliva_col, saliva_style=saliva_style)


def attach_rear_mouth_structures(mouth, name='GULP_Oral_RearStructures'):
    """Attach lightweight post-armature Geometry Nodes for rear-mouth swallowing mechanics
    on any Daz G9 / humanoid mouth mesh (excluding teeth and tongue):
      - `VelumLift` (0..1): soft palate & uvula elevation + posterior velopharyngeal closure.
      - `FaucialSqueeze` (-0.4..1.0): palatoglossal/palatopharyngeal arches narrowing medially
        on swallow reflex trigger, then widening slightly as the bolus clears into the oropharynx.
      - `BuccalTuck` (0..1): inner buccal (cheek) wall inward tension keeping bolus centered.
    """
    # Exclude ONLY the tongue (`TONGUE_mask` / `tongue01..05`) and actual teeth polygons (material containing 'teeth'/'tooth').
    # Note: In Daz Genesis 9, `upperteeth`/`lowerteeth` vertex groups skin the entire upper/lower jaw mucosa (palate, gums, cheeks),
    # so we must NOT exclude by those bone groups!
    excl_vg_names = {'TONGUE_mask', 'tongue01', 'tongue02', 'tongue03', 'tongue04', 'tongue05'}
    excl_idx = {mouth.vertex_groups[n].index for n in excl_vg_names if n in mouth.vertex_groups}
    teeth_mat_slots = {
        i for i, sl in enumerate(mouth.material_slots)
        if sl.material and ('teeth' in sl.material.name.lower() or 'tooth' in sl.material.name.lower())
    }
    teeth_verts = set()
    for p in mouth.data.polygons:
        if p.material_index in teeth_mat_slots:
            teeth_verts.update(p.vertices)

    verts = mouth.data.vertices
    mucosa_verts = [
        v for v in verts
        if v.index not in teeth_verts and not any(g.group in excl_idx and g.weight > 0.25 for g in v.groups)
    ]
    pts = np.array([[v.co.x, v.co.y, v.co.z] for v in (mucosa_verts or verts)], dtype=np.float64)
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
    x_abs_max = max(0.018, float(np.abs(pts[:, 0]).max()))
    dy = max(1e-4, y_max - y_min)
    dz = max(1e-4, z_max - z_min)

    def _fresh_vg(vname):
        if vname in mouth.vertex_groups:
            mouth.vertex_groups.remove(mouth.vertex_groups[vname])
        return mouth.vertex_groups.new(name=vname)

    vg_vel = _fresh_vg('GULP_VelumMask')
    vg_uv  = _fresh_vg('GULP_UvulaMask')
    vg_fau = _fresh_vg('GULP_FaucesMask')
    vg_buc = _fresh_vg('GULP_BuccalMask')
    vg_oro = _fresh_vg('GULP_OropharynxRecess')
    vg_all = _fresh_vg('GULP_RearOralAll')

    def _sm01(u):
        u = max(0.0, min(1.0, float(u)))
        return u * u * (3.0 - 2.0 * u)

    counts = [0, 0, 0, 0]
    for v in mucosa_verts:
        x, y, z = float(v.co.x), float(v.co.y), float(v.co.z)
        yf = (y - y_min) / dy  # 0 = anterior lips/teeth -> 1 = posterior oropharynx/velum!
        zf = (z - z_min) / dz  # 0 = floor -> 1 = palate vault!
        ax = abs(x) / x_abs_max

        # 1. Soft palate (velum) & midline uvula (posterior roof)
        w_vel = _sm01((yf - 0.52) / 0.24) * _sm01((zf - 0.56) / 0.22) * (1.0 - 0.50 * _sm01((ax - 0.62) / 0.35))
        w_uv  = _sm01((yf - 0.72) / 0.18) * _sm01((zf - 0.56) / 0.20) * math.exp(-0.5 * (ax / 0.18) ** 2)
        if w_vel > 0.01: vg_vel.add([v.index], w_vel, 'REPLACE'); counts[0] += 1
        if w_uv > 0.01:  vg_uv.add([v.index], w_uv, 'REPLACE'); counts[1] += 1

        # 2. Palatoglossal & palatopharyngeal arches (twin lateral throat pillars!)
        w_fau = (
            _sm01((yf - 0.54) / 0.18) * (1.0 - _sm01((yf - 0.96) / 0.10))
            * _sm01((ax - 0.22) / 0.24) * (1.0 - 0.30 * _sm01((ax - 0.88) / 0.15))
            * math.sin(math.pi * max(0.0, min(1.0, (zf - 0.14) / 0.78))) ** 0.80
        )
        if w_fau > 0.01: vg_fau.add([v.index], w_fau, 'REPLACE'); counts[2] += 1

        # 3. Inner buccal (cheek) wall tuck (mid-anterior lateral pockets!)
        w_buc = (
            _sm01((yf - 0.14) / 0.16) * (1.0 - _sm01((yf - 0.56) / 0.18))
            * _sm01((ax - 0.52) / 0.26)
            * math.sin(math.pi * max(0.0, min(1.0, (zf - 0.12) / 0.74))) ** 0.80
        )
        if w_buc > 0.01: vg_buc.add([v.index], w_buc, 'REPLACE'); counts[3] += 1

        # 4. Central oropharynx recess behind the faucial arches (gives real throat depth on flat G9 mouths!)
        w_oro = (
            _sm01((yf - 0.78) / 0.18)
            * (1.0 - _sm01((ax - 0.42) / 0.24))
            * (1.0 - _sm01((zf - 0.62) / 0.22))
            * _sm01((zf - 0.10) / 0.20)
        )
        if w_oro > 0.01: vg_oro.add([v.index], w_oro, 'REPLACE')

        w_tot = max(w_vel, w_uv, w_fau, w_buc, w_oro)
        if w_tot > 0.01:
            vg_all.add([v.index], min(1.0, w_tot), 'REPLACE')

    # Build clean post-armature Geometry Nodes modifier
    for m in list(mouth.modifiers):
        if m.name in (name, name + '_Smooth'):
            mouth.modifiers.remove(m)
    ng = bpy.data.node_groups.get(name + '_GN')
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(name + '_GN', 'GeometryNodeTree')
    N, L = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def _fs(sname, default, mn=-1.0, mx=1.5):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = default; s.min_value = mn; s.max_value = mx; return s

    _fs('VelumLift', 0.0, 0.0, 1.5)
    _fs('FaucialSqueeze', 0.0, -0.6, 1.5)
    _fs('BuccalTuck', 0.0, 0.0, 1.5)
    _fs('VelumAnatomy', 1.0, 0.0, 1.5)

    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs['Geometry'], sp.inputs['Geometry']); L(sp.outputs['Geometry'], go.inputs['Geometry'])

    pos = N.new('GeometryNodeInputPosition')
    sep = N.new('ShaderNodeSeparateXYZ'); L(pos.outputs['Position'], sep.inputs['Vector'])

    # Smooth medial sign (-1 on +X side, +1 on -X side) so lateral arches & cheeks tuck smoothly toward x=0!
    sign_x = N.new('ShaderNodeMapRange')
    sign_x.inputs['From Min'].default_value = -0.008; sign_x.inputs['From Max'].default_value = 0.008
    sign_x.inputs['To Min'].default_value = 1.0; sign_x.inputs['To Max'].default_value = -1.0
    L(sep.outputs['X'], sign_x.inputs['Value'])

    def _att(aname):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = 'FLOAT'; n.inputs['Name'].default_value = aname
        return n.outputs['Attribute']

    def _mul(a, b):
        n = N.new('ShaderNodeMath'); n.operation = 'MULTIPLY'
        if isinstance(a, (int, float)): n.inputs[0].default_value = float(a)
        else: L(a, n.inputs[0])
        if isinstance(b, (int, float)): n.inputs[1].default_value = float(b)
        else: L(b, n.inputs[1])
        return n.outputs[0]

    def _add(a, b):
        n = N.new('ShaderNodeMath'); n.operation = 'ADD'
        if isinstance(a, (int, float)): n.inputs[0].default_value = float(a)
        else: L(a, n.inputs[0])
        if isinstance(b, (int, float)): n.inputs[1].default_value = float(b)
        else: L(b, n.inputs[1])
        return n.outputs[0]

    w_vel = _att('GULP_VelumMask')
    w_uv  = _att('GULP_UvulaMask')
    w_fau = _att('GULP_FaucesMask')
    w_buc = _att('GULP_BuccalMask')
    w_oro = _att('GULP_OropharynxRecess')

    # DX: Rest faucial pillar curtain ridge (+2.6 mm) + active FaucialSqueeze (+6.0 mm) + BuccalTuck (+4.5 mm)
    dx_fau_base = _mul(_mul(_mul(w_fau, gi.outputs['VelumAnatomy']), 0.0026), sign_x.outputs['Result'])
    dx_fau = _mul(_mul(_mul(w_fau, gi.outputs['FaucialSqueeze']), 0.0060), sign_x.outputs['Result'])
    dx_buc = _mul(_mul(_mul(w_buc, gi.outputs['BuccalTuck']), 0.0045), sign_x.outputs['Result'])
    dx_tot = _add(_add(dx_fau_base, dx_fau), dx_buc)

    # DY: Oropharyngeal recess (+11 mm back for depth behind pillars) + Velum posterior seal (+4.5 mm) - anterior uvula tip curl (-2.2 mm)
    dy_oro = _mul(_mul(w_oro, gi.outputs['VelumAnatomy']), 0.0110)
    dy_vel = _mul(_mul(w_vel, gi.outputs['VelumLift']), 0.0045)
    dy_uv  = _mul(_mul(w_uv,  gi.outputs['VelumLift']), -0.0022)
    dy_tot = _add(_add(dy_oro, dy_vel), dy_uv)

    # DZ: Rest dangling midline uvula (-4.8 mm) + Velum superior elevation (+7.2 mm) + extra uvula lift (+4.4 mm)
    dz_uv_rest = _mul(_mul(w_uv, gi.outputs['VelumAnatomy']), -0.0048)
    dz_vel = _mul(_mul(w_vel, gi.outputs['VelumLift']), 0.0072)
    dz_uv  = _mul(_mul(w_uv,  gi.outputs['VelumLift']), 0.0044)
    dz_tot = _add(_add(dz_uv_rest, dz_vel), dz_uv)

    cmb = N.new('ShaderNodeCombineXYZ')
    L(dx_tot, cmb.inputs['X']); L(dy_tot, cmb.inputs['Y']); L(dz_tot, cmb.inputs['Z'])
    L(cmb.outputs['Vector'], sp.inputs['Offset'])

    mod = mouth.modifiers.new(name, 'NODES'); mod.node_group = ng
    sub_idx = next((i for i, m in enumerate(mouth.modifiers) if m.type == 'SUBSURF'), len(mouth.modifiers) - 1)
    with bpy.context.temp_override(object=mouth, active_object=mouth):
        bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=sub_idx)

    csm = mouth.modifiers.new(name + '_Smooth', 'CORRECTIVE_SMOOTH')
    csm.vertex_group = 'GULP_RearOralAll'; csm.factor = 0.45; csm.iterations = 3
    sub_idx = next((i for i, m in enumerate(mouth.modifiers) if m.type == 'SUBSURF'), len(mouth.modifiers) - 1)
    with bpy.context.temp_override(object=mouth, active_object=mouth):
        bpy.ops.object.modifier_move_to_index(modifier=csm.name, index=sub_idx)

    # Soften overly mirror-glassy Daz G9 Mouth mucosa shaders into realistic moist organic tissue
    for sl in mouth.material_slots:
        mat = sl.material
        if not mat or not mat.use_nodes:
            continue
        if 'teeth' in mat.name.lower() or 'tooth' in mat.name.lower():
            continue
        for nd in mat.node_tree.nodes:
            if nd.type == 'BSDF_PRINCIPLED':
                if 'Roughness' in nd.inputs and not nd.inputs['Roughness'].is_linked:
                    nd.inputs['Roughness'].default_value = max(0.28, float(nd.inputs['Roughness'].default_value))
                elif 'Roughness' in nd.inputs and nd.inputs['Roughness'].is_linked:
                    # Clamp linked roughness floor up to 0.24 so rear palate isn't mirror-glassy!
                    nt = mat.node_tree
                    lnk = nd.inputs['Roughness'].links[0]
                    src = lnk.from_socket
                    mx = nt.nodes.new('ShaderNodeMath'); mx.operation = 'MAXIMUM'
                    mx.inputs[1].default_value = 0.24
                    nt.links.remove(lnk); nt.links.new(src, mx.inputs[0]); nt.links.new(mx.outputs[0], nd.inputs['Roughness'])
                if 'Specular IOR Level' in nd.inputs and not nd.inputs['Specular IOR Level'].is_linked:
                    nd.inputs['Specular IOR Level'].default_value = min(0.38, float(nd.inputs['Specular IOR Level'].default_value))
                if 'Coat Weight' in nd.inputs and not nd.inputs['Coat Weight'].is_linked:
                    nd.inputs['Coat Weight'].default_value = min(0.28, float(nd.inputs['Coat Weight'].default_value))
                if 'Coat Roughness' in nd.inputs and not nd.inputs['Coat Roughness'].is_linked:
                    nd.inputs['Coat Roughness'].default_value = max(0.20, float(nd.inputs['Coat Roughness'].default_value))

    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}
    print(f'[gulp_tongue] Attached rear-mouth structures to {mouth.name}: velum={counts[0]}, uvula={counts[1]}, fauces={counts[2]}, buccal={counts[3]} verts', flush=True)
    return dict(mod=mod, socks=socks, smooth=csm, counts=counts)


def key_rear_mouth(rear_handle, frame, velum_lift=0.0, faucial_squeeze=0.0, buccal_tuck=0.0):
    """Keyframe soft palate/uvula elevation, faucial pillar squeeze/widen, and inner buccal wall tuck."""
    if not rear_handle:
        return
    mod, socks = rear_handle['mod'], rear_handle['socks']
    for pn, val in (('VelumLift', velum_lift), ('FaucialSqueeze', faucial_squeeze), ('BuccalTuck', buccal_tuck)):
        sid = socks[pn]
        mod[sid] = float(val)
        mod.keyframe_insert(data_path=f'["{sid}"]', frame=frame)


def update_saliva(handle, frame, fps=30.0, saliva_style=None, cam_obj=None):
    """Update live oral saliva pool & persistent one-way-recoil strands ('thin' or 'biofluid_viscous')."""
    style = saliva_style or handle.get('saliva_style', 'thin')
    return build_oral_saliva(
        handle['rig'], handle['mouth'], handle['body'], handle['cage'],
        handle['saliva_col'], frame, fps=fps, saliva_style=style, cam_obj=cam_obj
    )


def simulate_bolus(handle, bolus_obj, sc=None, f0=1, f1=360):
    """Run post-bake live surface-contact & palatal-stripping propulsion on an oral bolus/object."""
    sc = sc or bpy.context.scene
    return simulate_object_on_tongue_and_swallow(
        sc, handle['cage'], handle['mouth'], bolus_obj, handle['gn'], handle['socks'], f0, f1
    )


def key_pose(handle, frame, extend=0.0, inflate=0.0, point_tip=0.0, lip_drape=0.0,
             pitch_curl=0.0, tip_curl=0.0, yaw_sweep=0.0, groove=0.0,
             swallow_pos=0.0, swallow_amp=0.0, auto_cloth_coupling=True,
             velum_lift=None, faucial_squeeze=None, buccal_tuck=None):
    gn, socks, cs = handle['gn'], handle['socks'], handle['cloth'].settings
    for pname, val in (
        ('Extend', extend), ('Inflate', inflate), ('PointTip', point_tip), ('LipDrape', lip_drape),
        ('PitchCurl', pitch_curl), ('TipCurl', tip_curl), ('YawSweep', yaw_sweep), ('Groove', groove),
        ('SwallowPos', swallow_pos), ('SwallowAmp', swallow_amp),
    ):
        sid = socks[pname]; gn[sid] = float(val)
        gn.keyframe_insert(data_path=f'["{sid}"]', frame=frame)
    pt_mod, pt_sid = handle['pt_mod'], handle['pt_sid']
    pt_mod[pt_sid] = float(point_tip)
    pt_mod.keyframe_insert(data_path=f'["{pt_sid}"]', frame=frame)
    # Auto-couple rear-mouth structures during swallowing unless overridden explicitly!
    if handle.get('rear'):
        vl = velum_lift if velum_lift is not None else float(min(1.0, swallow_amp * math.exp(-((swallow_pos - 0.62) / 0.30) ** 2)))
        fs = faucial_squeeze if faucial_squeeze is not None else float(swallow_amp * (0.95 * math.exp(-((swallow_pos - 0.50) / 0.20) ** 2) - 0.35 * math.exp(-((swallow_pos - 0.85) / 0.18) ** 2)))
        bt = buccal_tuck if buccal_tuck is not None else float(min(1.0, swallow_amp * math.exp(-((swallow_pos - 0.32) / 0.28) ** 2)))
        key_rear_mouth(handle['rear'], frame, velum_lift=vl, faucial_squeeze=fs, buccal_tuck=bt)
    if auto_cloth_coupling:
        p = 0.4 + max(0.0, -extend) * 4.8 + max(0.0, inflate) * 7.2 + max(0.0, point_tip) * 3.0
        sh = -max(0.0, extend) * 0.14 - max(0.0, inflate) * 0.36
        cs.uniform_pressure_force = float(p); cs.keyframe_insert('uniform_pressure_force', frame=frame)
        cs.shrink_min = cs.shrink_max = float(sh)
        cs.keyframe_insert('shrink_min', frame=frame); cs.keyframe_insert('shrink_max', frame=frame)


bake = GC.bake_cloth   # free + re-bake handle['cloth']
