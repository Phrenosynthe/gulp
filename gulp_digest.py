"""gulp_digest.py -- Biomechanical Digestion & Dissolving Engine v2 for Gulp
(Blender 5.1+ Cycles & EEVEE -- Gemini 4 Neon, Dec 1, 2026).

Transforms any target object (single solid like a mint, multi-mesh rigged character,
or larger animal like a rat) submerged in or coated by a Gulp BioFluidFX gastric pool
through a physically coupled dissolution sequence driven by `DigestProgress` in [0.0, 1.0]:

  1. Volume-Ratio-Coupled Liquid Transformation: automatically estimates the target's
     3D volume vs the gastric pool's volume (`V_obj / V_pool`) so small items (mint) produce
     a delicate localized tinted swirl, mid-sized targets (a human-sized character) produce moderate
     semi-translucent clouding, and large targets (rat) produce a thick, turbid emulsion!
  2. Juice-Exposure-Gated Dissolution (`exposure_mode='submerged_and_coated'` or `'submerged_only'`
     or `'uniform'`): both geometric slump/erosion AND solid->gel->liquid->alpha shader morph
     operate at full strength ONLY on parts submerged at/below `PoolZ` (or wetted by pre-coating),
     so parts sticking above the meniscus stay intact until gravity slumps them down into the juice!
  3. Time-Adjustable & Scene-Controllable Scheduling (`schedule_digestion(handle, f_start, duration_frames)`):
     start dissolving on any scene frame and tune total digestion duration & easing curve freely.
  4. Active Effervescent Fizz & Rising Emulsion Micro-Bubbles ringed around the dissolving margin.

Quick Usage:
  from bl_ext.blender_org.gulp import gulp_digest as GD

  dh = GD.attach_digest_target(
      target_objs=objs,
      pool_z=Z_POOL,
      floor_z=Z_POOL - 0.010,
      dissolve_color=(0.88, 0.44, 0.46),
      exposure_mode='submerged_and_coated',  # or 'submerged_only', 'uniform'
      coated_rate=0.22,                      # subtle digestion on juice-coated dry surfaces
  )
  GD.schedule_digestion(dh, f_start=18, duration_frames=108, curve='smooth')
  # Per-frame (inside render loop):
  p = GD.progress_at(dh, fr)
  GD.set_progress(dh, p, pool_z=live_pool_z)
  GD.build_coupled_digest_pool(dh, col, center_pool=..., progress=p, frame=fr, ...)
"""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix

from . import gulp_biofluid as GBF
from .gulp_common import smoothstep as _sm
from . import gulp_common as GC




# ---------------------------------------------------------------------------
# 1. SHARED SHADER CLOCK NODE GROUP (ZERO DRIVERS, KEYFRAMABLE ONCE)
# ---------------------------------------------------------------------------
def _get_or_create_clock_group(name='GULP_Digest_Clock', pool_z=-0.05):
    return GC.value_clock(name, [('Progress', 'DigestProgressVal', 0.0), ('PoolZ', 'DigestPoolZVal', pool_z)])


# ---------------------------------------------------------------------------
# 2. GEOMETRY NODES: JUICE-EXPOSURE-GATED SLUMP + SPREAD + EROSION
# ---------------------------------------------------------------------------
def _build_digest_deform_gn(name='GULP_Digest_Deform'):
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    N, L = ng.nodes, ng.links.new

    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def _f_sock(sname, default, mn=0.0, mx=1.0):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = default
        s.min_value = mn
        s.max_value = mx
        return s

    def _v_sock(sname, default=(0.0, 0.0, 0.0)):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketVector')
        s.default_value = default
        return s

    _f_sock('DigestProgress', 0.0, 0.0, 1.0)
    _f_sock('SpreadXY', 0.72, 0.0, 3.0)
    _f_sock('ErodeAmp', 0.0045, 0.0, 0.1)
    _f_sock('NoiseScale', 28.0, 1.0, 200.0)
    _f_sock('ObjectHeight', 0.03, 0.002, 5.0)
    _f_sock('ExposureBand', 0.014, 0.001, 2.0)
    _f_sock('CoatedRate', 0.25, 0.0, 1.0)
    _v_sock('CenterLocal', (0.0, 0.0, 0.0))
    _v_sock('FloorPtLocal', (0.0, 0.0, 0.0))
    _v_sock('PoolPtLocal', (0.0, 0.0, 0.0))
    _v_sock('WorldUpLocal', (0.0, 0.0, 1.0))

    gin = N.new('NodeGroupInput')
    gout = N.new('NodeGroupOutput')
    sp = N.new('GeometryNodeSetPosition')
    L(gin.outputs['Geometry'], sp.inputs['Geometry'])
    L(sp.outputs['Geometry'], gout.inputs['Geometry'])

    pos = N.new('GeometryNodeInputPosition')
    nrm = N.new('GeometryNodeInputNormal')

    # Local offset from CenterLocal
    dvec = N.new('ShaderNodeVectorMath'); dvec.operation = 'SUBTRACT'
    L(pos.outputs['Position'], dvec.inputs[0])
    L(gin.outputs['CenterLocal'], dvec.inputs[1])

    # World-vertical height above FloorPtLocal along WorldUpLocal (works for ANY rotated rig!)
    fvec = N.new('ShaderNodeVectorMath'); fvec.operation = 'SUBTRACT'
    L(pos.outputs['Position'], fvec.inputs[0])
    L(gin.outputs['FloorPtLocal'], fvec.inputs[1])
    h_dot = N.new('ShaderNodeVectorMath'); h_dot.operation = 'DOT_PRODUCT'
    L(fvec.outputs['Vector'], h_dot.inputs[0])
    L(gin.outputs['WorldUpLocal'], h_dot.inputs[1])
    h_pos = N.new('ShaderNodeMath'); h_pos.operation = 'MAXIMUM'
    L(h_dot.outputs['Value'], h_pos.inputs[0]); h_pos.inputs[1].default_value = 0.0

    # World-vertical height ABOVE the gastric liquid surface `PoolPtLocal`!
    pvec = N.new('ShaderNodeVectorMath'); pvec.operation = 'SUBTRACT'
    L(pos.outputs['Position'], pvec.inputs[0])
    L(gin.outputs['PoolPtLocal'], pvec.inputs[1])
    above_dot = N.new('ShaderNodeVectorMath'); above_dot.operation = 'DOT_PRODUCT'
    L(pvec.outputs['Vector'], above_dot.inputs[0])
    L(gin.outputs['WorldUpLocal'], above_dot.inputs[1])

    # Juice exposure mask: 1.0 below/at meniscus -> ramps smoothly down to CoatedRate above ExposureBand!
    # Also as global DigestProgress > 0.45, gravity collapse pulls upper portions progressively into the pool!
    exp_map = N.new('ShaderNodeMapRange')
    exp_map.inputs['From Min'].default_value = 0.0
    L(gin.outputs['ExposureBand'], exp_map.inputs['From Max'])
    exp_map.inputs['To Min'].default_value = 1.0
    L(gin.outputs['CoatedRate'], exp_map.inputs['To Max'])
    L(above_dot.outputs['Value'], exp_map.inputs['Value'])

    # Progressive sink factor: once submerged base softens (progress > 0.30), upper mass loses support & sinks into juice!
    sink_ramp = N.new('ShaderNodeMapRange')
    sink_ramp.inputs['From Min'].default_value = 0.25
    sink_ramp.inputs['From Max'].default_value = 0.92
    sink_ramp.inputs['To Min'].default_value = 0.0
    sink_ramp.inputs['To Max'].default_value = 1.0
    L(gin.outputs['DigestProgress'], sink_ramp.inputs['Value'])

    exp_eff = N.new('ShaderNodeMath'); exp_eff.operation = 'MAXIMUM'
    L(exp_map.outputs['Result'], exp_eff.inputs[0])
    L(sink_ramp.outputs['Result'], exp_eff.inputs[1])

    # Horizontal radial vector perpendicular to WorldUpLocal
    d_up_dot = N.new('ShaderNodeVectorMath'); d_up_dot.operation = 'DOT_PRODUCT'
    L(dvec.outputs['Vector'], d_up_dot.inputs[0])
    L(gin.outputs['WorldUpLocal'], d_up_dot.inputs[1])
    d_up_vec = N.new('ShaderNodeVectorMath'); d_up_vec.operation = 'SCALE'
    L(gin.outputs['WorldUpLocal'], d_up_vec.inputs[0])
    L(d_up_dot.outputs['Value'], d_up_vec.inputs['Scale'])
    d_horiz = N.new('ShaderNodeVectorMath'); d_horiz.operation = 'SUBTRACT'
    L(dvec.outputs['Vector'], d_horiz.inputs[0])
    L(d_up_vec.outputs['Vector'], d_horiz.inputs[1])

    # Normalized height above floor
    h_div = N.new('ShaderNodeMath'); h_div.operation = 'DIVIDE'
    L(h_pos.outputs['Value'], h_div.inputs[0]); L(gin.outputs['ObjectHeight'], h_div.inputs[1])
    h_norm = N.new('ShaderNodeClamp')
    L(h_div.outputs['Value'], h_norm.inputs['Value'])

    # Local exposure-weighted dissolution progress
    p_exp = N.new('ShaderNodeMath'); p_exp.operation = 'MULTIPLY'
    L(gin.outputs['DigestProgress'], p_exp.inputs[0])
    L(exp_eff.outputs['Value'], p_exp.inputs[1])
    p_pow = N.new('ShaderNodeMath'); p_pow.operation = 'POWER'
    L(p_exp.outputs['Value'], p_pow.inputs[0]); p_pow.inputs[1].default_value = 1.18

    # 4D flowing organic noise for enzyme erosion & uneven melting margin
    nz = N.new('ShaderNodeTexNoise')
    nz.noise_dimensions = '4D'
    nz.inputs['Detail'].default_value = 4.0
    nz.inputs['Roughness'].default_value = 0.58
    L(pos.outputs['Position'], nz.inputs['Vector'])
    L(gin.outputs['NoiseScale'], nz.inputs['Scale'])
    w_mul = N.new('ShaderNodeMath'); w_mul.operation = 'MULTIPLY'
    L(gin.outputs['DigestProgress'], w_mul.inputs[0]); w_mul.inputs[1].default_value = 2.4
    L(w_mul.outputs['Value'], nz.inputs['W'])
    nz_c = N.new('ShaderNodeMath'); nz_c.operation = 'SUBTRACT'
    L(nz.outputs['Fac'], nz_c.inputs[0]); nz_c.inputs[1].default_value = 0.50

    # 1) Lateral volume-conserving spread strictly gated by juice submergence (`exp_map`, NOT mid-air!)
    inv_h = N.new('ShaderNodeMath'); inv_h.operation = 'MULTIPLY_ADD'
    L(h_norm.outputs['Result'], inv_h.inputs[0]); inv_h.inputs[1].default_value = -0.80; inv_h.inputs[2].default_value = 1.05
    inv_hc = N.new('ShaderNodeClamp'); L(inv_h.outputs['Value'], inv_hc.inputs['Value'])
    nz_mod = N.new('ShaderNodeMath'); nz_mod.operation = 'MULTIPLY_ADD'
    L(nz_c.outputs['Value'], nz_mod.inputs[0]); nz_mod.inputs[1].default_value = 0.55; nz_mod.inputs[2].default_value = 1.0
    sp1 = N.new('ShaderNodeMath'); sp1.operation = 'MULTIPLY'
    L(gin.outputs['SpreadXY'], sp1.inputs[0]); L(p_pow.outputs['Value'], sp1.inputs[1])
    sp2 = N.new('ShaderNodeMath'); sp2.operation = 'MULTIPLY'
    L(sp1.outputs['Value'], sp2.inputs[0]); L(inv_hc.outputs['Result'], sp2.inputs[1])
    sp3 = N.new('ShaderNodeMath'); sp3.operation = 'MULTIPLY'
    L(sp2.outputs['Value'], sp3.inputs[0]); L(nz_mod.outputs['Value'], sp3.inputs[1])

    spread_vec = N.new('ShaderNodeVectorMath'); spread_vec.operation = 'SCALE'
    L(d_horiz.outputs['Vector'], spread_vec.inputs[0]); L(sp3.outputs['Value'], spread_vec.inputs['Scale'])

    # 2) World-vertical gravity slump along -WorldUpLocal (pulls above-pool parts smoothly down into the juice!)
    sl_1 = N.new('ShaderNodeMath'); sl_1.operation = 'MULTIPLY'
    L(p_pow.outputs['Value'], sl_1.inputs[0]); sl_1.inputs[1].default_value = -0.88
    sl_2 = N.new('ShaderNodeMath'); sl_2.operation = 'MULTIPLY'
    L(sl_1.outputs['Value'], sl_2.inputs[0]); L(h_pos.outputs['Value'], sl_2.inputs[1])
    slump_vec = N.new('ShaderNodeVectorMath'); slump_vec.operation = 'SCALE'
    L(gin.outputs['WorldUpLocal'], slump_vec.inputs[0]); L(sl_2.outputs['Value'], slump_vec.inputs['Scale'])

    cmb_slump = N.new('ShaderNodeVectorMath'); cmb_slump.operation = 'ADD'
    L(spread_vec.outputs['Vector'], cmb_slump.inputs[0])
    L(slump_vec.outputs['Vector'], cmb_slump.inputs[1])

    # 3) Organic enzyme erosion along surface normal (strictly weighted by juice exposure!)
    er_n = N.new('ShaderNodeMath'); er_n.operation = 'MULTIPLY_ADD'
    L(nz_c.outputs['Value'], er_n.inputs[0]); er_n.inputs[1].default_value = 1.4; er_n.inputs[2].default_value = -0.35
    er_1 = N.new('ShaderNodeMath'); er_1.operation = 'MULTIPLY'
    L(gin.outputs['ErodeAmp'], er_1.inputs[0]); L(p_pow.outputs['Value'], er_1.inputs[1])
    er_2 = N.new('ShaderNodeMath'); er_2.operation = 'MULTIPLY'
    L(er_1.outputs['Value'], er_2.inputs[0]); L(er_n.outputs['Value'], er_2.inputs[1])

    er_vec = N.new('ShaderNodeVectorMath'); er_vec.operation = 'SCALE'
    L(nrm.outputs['Normal'], er_vec.inputs[0]); L(er_2.outputs['Value'], er_vec.inputs['Scale'])

    tot_off = N.new('ShaderNodeVectorMath'); tot_off.operation = 'ADD'
    L(cmb_slump.outputs['Vector'], tot_off.inputs[0]); L(er_vec.outputs['Vector'], tot_off.inputs[1])
    L(tot_off.outputs['Vector'], sp.inputs['Offset'])

    return ng


# ---------------------------------------------------------------------------
# 3. NON-DESTRUCTIVE JUICE-EXPOSURE-GATED SHADER MORPH
# ---------------------------------------------------------------------------
def _wrap_material_for_digestion(mat, clock_group, dissolve_color=(0.30, 0.80, 0.68),
                                 noise_scale=24.0, exposure_band=0.016,
                                 coated_rate=0.25, prefix='GULP_Dig'):
    """Duplicate & non-destructively wrap a material with the juice-exposure-gated
    solid -> wet gel -> viscous liquid -> noise-eroded transparency cascade!
    Uses world-space `Geometry.Position.Z` vs live `clock_group.PoolZ` so parts above
    the liquid stay solid longer until they slump into the juices."""
    dname = f'{prefix}_{mat.name}'
    if dname in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[dname])
    dm = mat.copy()
    dm.name = dname
    dm.use_nodes = True
    nt = dm.node_tree
    N, L = nt.nodes, nt.links.new

    out = next((n for n in N if n.type == 'OUTPUT_MATERIAL'), None)
    if out is None:
        out = N.new('ShaderNodeOutputMaterial')
    surf_inp = out.inputs['Surface']
    orig_socket = surf_inp.links[0].from_socket if surf_inp.is_linked else None
    if orig_socket is None:
        fb = N.new('ShaderNodeBsdfPrincipled')
        fb.inputs['Base Color'].default_value = (*dissolve_color[:3], 1.0)
        orig_socket = fb.outputs['BSDF']
    else:
        for lnk in list(surf_inp.links):
            nt.links.remove(lnk)

    # Shared clock (Progress + live PoolZ!)
    clk = N.new('ShaderNodeGroup')
    clk.node_tree = clock_group

    # World-space height above PoolZ for exact juice-exposure gating!
    geom = N.new('ShaderNodeNewGeometry')
    sep_w = N.new('ShaderNodeSeparateXYZ')
    L(geom.outputs['Position'], sep_w.inputs['Vector'])
    above_w = N.new('ShaderNodeMath'); above_w.operation = 'SUBTRACT'
    L(sep_w.outputs['Z'], above_w.inputs[0])
    L(clk.outputs['PoolZ'], above_w.inputs[1])

    # exposure_w: 1.0 when submerged (above <= 0) -> ramps to coated_rate above exposure_band!
    exp_mr = N.new('ShaderNodeMapRange')
    exp_mr.inputs['From Min'].default_value = 0.0
    exp_mr.inputs['From Max'].default_value = max(0.002, float(exposure_band))
    exp_mr.inputs['To Min'].default_value = 1.0
    exp_mr.inputs['To Max'].default_value = float(coated_rate)
    L(above_w.outputs['Value'], exp_mr.inputs['Value'])

    # Effective local shader progress = Progress * exposure_w (and cleanly finishes to 1.0 at Progress >= 0.94!)
    p_loc_raw = N.new('ShaderNodeMath'); p_loc_raw.operation = 'MULTIPLY'
    L(clk.outputs['Progress'], p_loc_raw.inputs[0])
    L(exp_mr.outputs['Result'], p_loc_raw.inputs[1])

    # 3D Object-space organic dissolution noise
    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = float(noise_scale)
    nz.inputs['Detail'].default_value = 4.0
    nz.inputs['Roughness'].default_value = 0.60
    L(tc.outputs['Object'], nz.inputs['Vector'])

    # Viscous translucent gel/liquid shader (low closure count!)
    gel = N.new('ShaderNodeBsdfPrincipled')
    gel.inputs['Base Color'].default_value = (dissolve_color[0], dissolve_color[1], dissolve_color[2], 1.0)
    gel.inputs['Roughness'].default_value = 0.032
    gel.inputs['IOR'].default_value = 1.355
    gel.inputs['Transmission Weight'].default_value = 0.72
    gel.inputs['Subsurface Weight'].default_value = 0.34
    gel.inputs['Subsurface Scale'].default_value = 0.010
    gel.inputs['Coat Weight'].default_value = 1.0
    gel.inputs['Coat Roughness'].default_value = 0.015
    gel.inputs['Emission Color'].default_value = (dissolve_color[0] * 0.55, dissolve_color[1] * 0.55, dissolve_color[2] * 0.55, 1.0)
    gel.inputs['Emission Strength'].default_value = 0.026

    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = 0.14
    bmp.inputs['Distance'].default_value = 0.002
    L(nz.outputs['Fac'], bmp.inputs['Height'])
    L(bmp.outputs['Normal'], gel.inputs['Normal'])

    # Morph 1: Solid -> Translucent Viscous Gel (driven by local juice-exposed progress!)
    m_sub = N.new('ShaderNodeMath'); m_sub.operation = 'SUBTRACT'
    L(p_loc_raw.outputs['Value'], m_sub.inputs[0]); m_sub.inputs[1].default_value = 0.06
    m_div = N.new('ShaderNodeMath'); m_div.operation = 'DIVIDE'
    L(m_sub.outputs['Value'], m_div.inputs[0]); m_div.inputs[1].default_value = 0.52
    n_off = N.new('ShaderNodeMath'); n_off.operation = 'MULTIPLY_ADD'
    L(nz.outputs['Fac'], n_off.inputs[0]); n_off.inputs[1].default_value = 0.34; n_off.inputs[2].default_value = -0.17
    m_add = N.new('ShaderNodeMath'); m_add.operation = 'ADD'
    L(m_div.outputs['Value'], m_add.inputs[0]); L(n_off.outputs['Value'], m_add.inputs[1])
    p_gate = N.new('ShaderNodeMapRange')
    p_gate.inputs['From Min'].default_value = 0.0; p_gate.inputs['From Max'].default_value = 0.10
    L(p_loc_raw.outputs['Value'], p_gate.inputs['Value'])
    m_cl = N.new('ShaderNodeClamp'); L(m_add.outputs['Value'], m_cl.inputs['Value'])
    m_fin = N.new('ShaderNodeMath'); m_fin.operation = 'MULTIPLY'
    L(m_cl.outputs['Result'], m_fin.inputs[0]); L(p_gate.outputs['Result'], m_fin.inputs[1])

    mix_gel = N.new('ShaderNodeMixShader')
    L(m_fin.outputs['Value'], mix_gel.inputs['Fac'])
    L(orig_socket, mix_gel.inputs[1])
    L(gel.outputs['BSDF'], mix_gel.inputs[2])

    # Morph 2: Viscous Gel -> Organic Noise-Eroded Transparency
    e_sub = N.new('ShaderNodeMath'); e_sub.operation = 'SUBTRACT'
    L(p_loc_raw.outputs['Value'], e_sub.inputs[0]); e_sub.inputs[1].default_value = 0.38
    e_div = N.new('ShaderNodeMath'); e_div.operation = 'DIVIDE'
    L(e_sub.outputs['Value'], e_div.inputs[0]); e_div.inputs[1].default_value = 0.54
    ne_off = N.new('ShaderNodeMath'); ne_off.operation = 'MULTIPLY_ADD'
    L(nz.outputs['Fac'], ne_off.inputs[0]); ne_off.inputs[1].default_value = 0.44; ne_off.inputs[2].default_value = -0.22
    e_add = N.new('ShaderNodeMath'); e_add.operation = 'ADD'
    L(e_div.outputs['Value'], e_add.inputs[0]); L(ne_off.outputs['Value'], e_add.inputs[1])
    e_gate = N.new('ShaderNodeMapRange')
    e_gate.inputs['From Min'].default_value = 0.32; e_gate.inputs['From Max'].default_value = 0.48
    L(p_loc_raw.outputs['Value'], e_gate.inputs['Value'])
    e_cl = N.new('ShaderNodeClamp'); L(e_add.outputs['Value'], e_cl.inputs['Value'])
    e_mul = N.new('ShaderNodeMath'); e_mul.operation = 'MULTIPLY'
    L(e_cl.outputs['Result'], e_mul.inputs[0]); L(e_gate.outputs['Result'], e_mul.inputs[1])
    # Force clean completion at global progress >= 0.94 so zero ghost pixels linger!
    e_end = N.new('ShaderNodeMapRange')
    e_end.inputs['From Min'].default_value = 0.91; e_end.inputs['From Max'].default_value = 0.99
    L(clk.outputs['Progress'], e_end.inputs['Value'])
    e_fin = N.new('ShaderNodeMath'); e_fin.operation = 'MAXIMUM'
    L(e_mul.outputs['Value'], e_fin.inputs[0]); L(e_end.outputs['Result'], e_fin.inputs[1])

    tr = N.new('ShaderNodeBsdfTransparent')
    mix_tr = N.new('ShaderNodeMixShader')
    L(e_fin.outputs['Value'], mix_tr.inputs['Fac'])
    L(mix_gel.outputs['Shader'], mix_tr.inputs[1])
    L(tr.outputs['BSDF'], mix_tr.inputs[2])

    # Cycles Shadow-Ray pass-through as object liquefies (eliminates dark ghost shadows!)
    lp = N.new('ShaderNodeLightPath')
    sh_fac = N.new('ShaderNodeMath'); sh_fac.operation = 'MULTIPLY'
    L(lp.outputs['Is Shadow Ray'], sh_fac.inputs[0])
    L(m_fin.outputs['Value'], sh_fac.inputs[1])
    tr_sh = N.new('ShaderNodeBsdfTransparent')
    mix_sh = N.new('ShaderNodeMixShader')
    L(sh_fac.outputs['Value'], mix_sh.inputs['Fac'])
    L(mix_tr.outputs['Shader'], mix_sh.inputs[1])
    L(tr_sh.outputs['BSDF'], mix_sh.inputs[2])

    L(mix_sh.outputs['Shader'], surf_inp)
    return dm


# ---------------------------------------------------------------------------
# 4. TARGET VOLUME ESTIMATOR (FOR PHYSICALLY SCALED LIQUID OPACITY / COLOR!)
# ---------------------------------------------------------------------------
def _estimate_target_volume_m3(target_objs, dg=None):
    """Estimate actual 3D solid volume (m^3) across one or more target meshes using
    signed tetrahedron volume (with safe bounding-ellipsoid fallback for open meshes)."""
    dg = dg or bpy.context.evaluated_depsgraph_get()
    total_vol = 0.0
    all_pts = []
    for o in target_objs:
        if o.type != 'MESH':
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        mw = o.matrix_world
        if len(me.vertices) >= 4:
            step = max(1, len(me.vertices) // 800)
            pts_o = []
            for vi in range(0, len(me.vertices), step):
                p = mw @ me.vertices[vi].co
                pts_o.append((p.x, p.y, p.z))
                all_pts.append((p.x, p.y, p.z))
            # Exact closed-mesh volume via bmesh (only for main/non-slime-duplicate bodies)
            if not o.name.startswith('SL_') and len(me.polygons) > 0:
                bm_v = bmesh.new()
                bm_v.from_mesh(me)
                bm_v.transform(mw)
                v_m3 = abs(float(bm_v.calc_volume(signed=True)))
                bm_v.free()
                # Guard against thin open sheets reporting huge spurious signed volume
                arr_o = np.array(pts_o, dtype=np.float64)
                bbox_v = float(np.prod(np.maximum(arr_o.max(0) - arr_o.min(0), 1e-4)))
                if 0.02 * bbox_v <= v_m3 <= 1.05 * bbox_v:
                    total_vol += v_m3
                else:
                    total_vol += 0.35 * bbox_v
        ev.to_mesh_clear()
    pts_arr = np.array(all_pts, dtype=np.float64) if all_pts else np.zeros((1, 3))
    if total_vol <= 1e-10 and len(pts_arr) >= 4:
        total_vol = float(np.prod(np.maximum(pts_arr.max(0) - pts_arr.min(0), 1e-4))) * 0.42
    return total_vol, pts_arr


# ---------------------------------------------------------------------------
# 5. PUBLIC API: ATTACH, SCHEDULE & UPDATE DIGESTION
# ---------------------------------------------------------------------------
def _build_float_clothes_gn(name='GULP_Digest_FloatClothes'):
    """Deflates non-dissolving garments (sports top, leggings, shoes) onto the live `PoolZ`
    meniscus as the body inside them dissolves, leaving limp empty clothes gently bobbing on
    the gastric pool surface!"""
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    N, L = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def _fs(sname, default, mn=-10.0, mx=10.0):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = default; s.min_value = mn; s.max_value = mx; return s
    def _vs(sname, default=(0.0, 0.0, 0.0)):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketVector')
        s.default_value = default; return s

    _fs('DigestProgress', 0.0, 0.0, 1.0)
    _fs('WaveTime', 0.0, -1e5, 1e5)
    _fs('DriftAmp', 0.004, 0.0, 0.2)
    _fs('FloatBias', 0.0045, -0.2, 0.5)
    _vs('PoolPtLocal', (0.0, 0.0, 0.0))
    _vs('WorldUpLocal', (0.0, 0.0, 1.0))

    gin, gout = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    sp = N.new('GeometryNodeSetPosition')
    L(gin.outputs['Geometry'], sp.inputs['Geometry']); L(sp.outputs['Geometry'], gout.inputs['Geometry'])
    pos = N.new('GeometryNodeInputPosition')

    # Signed height of garment vertex relative to (PoolPtLocal + FloatBias * WorldUpLocal) along WorldUpLocal
    pvec = N.new('ShaderNodeVectorMath'); pvec.operation = 'SUBTRACT'
    L(pos.outputs['Position'], pvec.inputs[0]); L(gin.outputs['PoolPtLocal'], pvec.inputs[1])
    h_raw = N.new('ShaderNodeVectorMath'); h_raw.operation = 'DOT_PRODUCT'
    L(pvec.outputs['Vector'], h_raw.inputs[0]); L(gin.outputs['WorldUpLocal'], h_raw.inputs[1])
    h_rel = N.new('ShaderNodeMath'); h_rel.operation = 'SUBTRACT'
    L(h_raw.outputs['Value'], h_rel.inputs[0]); L(gin.outputs['FloatBias'], h_rel.inputs[1])

    # Deflation & buoyancy ramp: waits until the underlying body actually softens (0.44 -> 0.92) so
    # upright intact clothes hug the chest/shoulders cleanly during dialogue, then collapse limp
    # (~74% flat, keeping 26% crumpled fold volume) and float buoyantly RIGHT ON the meniscus!
    def_mr = N.new('ShaderNodeMapRange')
    def_mr.inputs['From Min'].default_value = 0.44; def_mr.inputs['From Max'].default_value = 0.92
    def_mr.inputs['To Min'].default_value = 0.0; def_mr.inputs['To Max'].default_value = 0.76
    L(gin.outputs['DigestProgress'], def_mr.inputs['Value'])

    # Gentle floating ripple on the surface (alive wave undulation of limp empty fabric!)
    nz = N.new('ShaderNodeTexNoise'); nz.noise_dimensions = '4D'
    nz.inputs['Scale'].default_value = 10.0; nz.inputs['Detail'].default_value = 3.0
    L(pos.outputs['Position'], nz.inputs['Vector']); L(gin.outputs['WaveTime'], nz.inputs['W'])
    nz_c = N.new('ShaderNodeMath'); nz_c.operation = 'SUBTRACT'
    L(nz.outputs['Fac'], nz_c.inputs[0]); nz_c.inputs[1].default_value = 0.50

    rip = N.new('ShaderNodeMath'); rip.operation = 'MULTIPLY'
    L(nz_c.outputs['Value'], rip.inputs[0]); L(gin.outputs['DriftAmp'], rip.inputs[1])
    rip_w = N.new('ShaderNodeMath'); rip_w.operation = 'MULTIPLY'
    L(rip.outputs['Value'], rip_w.inputs[0]); L(def_mr.outputs['Result'], rip_w.inputs[1])

    # Pull both above-pool AND submerged cloth smoothly toward (PoolZ + FloatBias) so empty garments
    # rise buoyantly onto the liquid surface and float limp on top of the meniscus!
    pull = N.new('ShaderNodeMath'); pull.operation = 'MULTIPLY'
    L(h_rel.outputs['Value'], pull.inputs[0]); L(def_mr.outputs['Result'], pull.inputs[1])
    neg_pull = N.new('ShaderNodeMath'); neg_pull.operation = 'MULTIPLY'
    L(pull.outputs['Value'], neg_pull.inputs[0]); neg_pull.inputs[1].default_value = -1.0
    tot_up = N.new('ShaderNodeMath'); tot_up.operation = 'ADD'
    L(neg_pull.outputs['Value'], tot_up.inputs[0]); L(rip_w.outputs['Value'], tot_up.inputs[1])

    off = N.new('ShaderNodeVectorMath'); off.operation = 'SCALE'
    L(gin.outputs['WorldUpLocal'], off.inputs[0]); L(tot_up.outputs['Value'], off.inputs['Scale'])
    L(off.outputs['Vector'], sp.inputs['Offset'])
    return ng


def attach_digest_target(target_objs, pool_z, floor_z, dissolve_color=(0.24, 0.80, 0.68),
                         spread_xy=0.72, erode_amp=0.0045, noise_scale=28.0,
                         smooth_iters=8, exposure_mode='submerged_and_coated',
                         exposure_band=0.016, coated_rate=None,
                         emulsion_scale=1.0, volume_ratio_override=None,
                         keep_floating_objs=None,
                         clock_name='GULP_Digest_Clock', name_prefix='GULP_Dig'):
    """Attach Gulp v2's juice-exposure-gated dissolving deformation + shader morph to one
    or more MESH / CURVES objects.

    Parameters:
      exposure_mode:
        - 'submerged_and_coated': full rate at/below `pool_z` + capillary band, subtle rate (`0.22`)
          on juice-coated upper surfaces until gravity slumps them into the pool!
        - 'submerged_only': strictly `0.0` above the capillary meniscus until sunk into the liquid!
        - 'uniform': classic uniform rate across the entire object regardless of pool depth.
      emulsion_scale: multiplier on the volume-ratio-coupled pool opacity/color shift (default `1.0`).
      volume_ratio_override: optional manual `V_obj / V_pool` ratio override (None = auto-measured!).
    """
    if isinstance(target_objs, bpy.types.Object):
        target_objs = [target_objs]
    target_objs = [o for o in target_objs if o is not None and o.type in ('MESH', 'CURVES')]
    if not target_objs:
        raise ValueError('attach_digest_target requires at least one MESH or CURVES object')

    if coated_rate is None:
        if exposure_mode == 'uniform':
            coated_rate = 1.0
        elif exposure_mode == 'submerged_only':
            coated_rate = 0.0
        else:
            coated_rate = 0.22

    clock_ng = _get_or_create_clock_group(clock_name, pool_z=pool_z)
    deform_ng = _build_digest_deform_gn(f'{name_prefix}_Deform')

    dg = bpy.context.evaluated_depsgraph_get()
    target_vol_m3, pts_arr = _estimate_target_volume_m3(target_objs, dg=dg)
    center_w = pts_arr.mean(axis=0)
    z_min_w = float(pts_arr[:, 2].min())
    z_max_w = float(pts_arr[:, 2].max())
    obj_h_w = max(0.005, z_max_w - z_min_w)
    eff_floor_z = min(float(floor_z), z_min_w)

    gn_mods = []
    cs_mods = []
    float_mods = []
    wrapped_map = {}

    float_set = set(keep_floating_objs or [])
    dissolve_objs = [o for o in target_objs if o not in float_set]
    float_objs = [o for o in (keep_floating_objs or []) if o is not None and o.type == 'MESH']
    float_ng = _build_float_clothes_gn(f'{name_prefix}_FloatClothes') if float_objs else None

    # Isolate mesh data-blocks on floating garments BEFORE wrapping `dissolve_objs`, so shared-mesh
    # overlays (like `SL_*` wet shells) never overwrite the intact garment materials!
    # Also disable body-tracking shrinkwrap/barrier modifiers (`LK_outside_body`, `SHRINKWRAP`) on floating
    # clothes so they don't get dragged into distorted spikes as the underlying body mesh melts away!
    float_objs = list(dict.fromkeys(float_objs))
    for fo in float_objs:
        if fo.data is not None and fo.data.users > 1:
            fo.data = fo.data.copy()
        for m in fo.modifiers:
            if m.type == 'SHRINKWRAP' or 'outside_body' in m.name.lower() or m.name.startswith('LK_'):
                m.show_viewport = False
                m.show_render = False

    def _wrap_mat(m, sc_fac):
        if m is None:
            return None
        if m.name not in wrapped_map:
            wrapped_map[m.name] = _wrap_material_for_digestion(
                m, clock_ng, dissolve_color=dissolve_color,
                noise_scale=noise_scale * sc_fac,
                exposure_band=exposure_band,
                coated_rate=coated_rate,
                prefix=name_prefix,
            )
        return wrapped_map[m.name]

    for o in dissolve_objs:
        mw_inv = o.matrix_world.inverted()
        sx = max(1e-4, float(o.matrix_world.to_scale().length / math.sqrt(3.0)))
        c_loc = mw_inv @ Vector(center_w)
        p_floor_loc = mw_inv @ Vector((center_w[0], center_w[1], eff_floor_z))
        p_pool_loc = mw_inv @ Vector((center_w[0], center_w[1], float(pool_z)))
        up_loc = (mw_inv.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()

        for m in list(o.modifiers):
            if m.name in (f'{name_prefix}_GN', f'{name_prefix}_Soften'):
                o.modifiers.remove(m)

        gn = o.modifiers.new(f'{name_prefix}_GN', 'NODES')
        gn.node_group = deform_ng
        id_map = {item.name: item.identifier for item in deform_ng.interface.items_tree if item.in_out == 'INPUT'}
        gn[id_map['DigestProgress']] = 0.0
        gn[id_map['SpreadXY']] = float(spread_xy)
        gn[id_map['ErodeAmp']] = float(erode_amp / sx) if o.type == 'MESH' else 0.0
        gn[id_map['NoiseScale']] = float(noise_scale * sx)
        gn[id_map['ObjectHeight']] = float(obj_h_w / sx)
        gn[id_map['ExposureBand']] = float(exposure_band / sx)
        gn[id_map['CoatedRate']] = float(coated_rate)
        gn[id_map['CenterLocal']] = (float(c_loc.x), float(c_loc.y), float(c_loc.z))
        gn[id_map['FloorPtLocal']] = (float(p_floor_loc.x), float(p_floor_loc.y), float(p_floor_loc.z))
        gn[id_map['PoolPtLocal']] = (float(p_pool_loc.x), float(p_pool_loc.y), float(p_pool_loc.z))
        gn[id_map['WorldUpLocal']] = (float(up_loc.x), float(up_loc.y), float(up_loc.z))
        gn_mods.append((o, gn, id_map))

        if o.type == 'MESH':
            cs = o.modifiers.new(f'{name_prefix}_Soften', 'SMOOTH')
            cs.factor = 0.0
            cs.iterations = int(smooth_iters)
            cs_mods.append((o, cs))

        if len(o.data.materials) == 0 and o.type == 'MESH':
            bm_fb = bpy.data.materials.new(f'{name_prefix}_{o.name}_Base')
            bm_fb.use_nodes = True
            o.data.materials.append(bm_fb)
        for i_m, m in enumerate(o.data.materials):
            if m is not None:
                o.data.materials[i_m] = _wrap_mat(m, sx)
        for mod in o.modifiers:
            if mod.type == 'NODES' and mod.node_group is not None and mod.node_group != deform_ng:
                for nd in mod.node_group.nodes:
                    if nd.type == 'SET_MATERIAL':
                        m_in = nd.inputs.get('Material')
                        if m_in is not None and m_in.default_value is not None:
                            m_in.default_value = _wrap_mat(m_in.default_value, sx)

    # Non-dissolving garments (clothes/shoes) deflate limp onto the live pool meniscus and float afterward!
    for fo in float_objs:
        mw_inv = fo.matrix_world.inverted()
        sx = max(1e-4, float(fo.matrix_world.to_scale().length / math.sqrt(3.0)))
        p_pool_loc = mw_inv @ Vector((center_w[0], center_w[1], float(pool_z)))
        up_loc = (mw_inv.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        for m in list(fo.modifiers):
            if m.name in (f'{name_prefix}_FloatGN', f'{name_prefix}_FloatSmooth'):
                fo.modifiers.remove(m)
        fgn = fo.modifiers.new(f'{name_prefix}_FloatGN', 'NODES')
        fgn.node_group = float_ng
        fid = {item.name: item.identifier for item in float_ng.interface.items_tree if item.in_out == 'INPUT'}
        fgn[fid['DigestProgress']] = 0.0
        fgn[fid['WaveTime']] = 0.0
        fgn[fid['DriftAmp']] = float(0.0040 / sx)
        fgn[fid['FloatBias']] = float(0.0042 / sx)
        fgn[fid['PoolPtLocal']] = (float(p_pool_loc.x), float(p_pool_loc.y), float(p_pool_loc.z))
        fgn[fid['WorldUpLocal']] = (float(up_loc.x), float(up_loc.y), float(up_loc.z))
        float_mods.append((fo, fgn, fid))

    print(f'[gulp_digest] Attached to {len(dissolve_objs)} dissolving + {len(float_objs)} floating-clothes objects: '
          f'est_vol={target_vol_m3*1e6:.1f} cm^3, exposure={exposure_mode} (coated_rate={coated_rate:.2f}, band={exposure_band*1000:.1f}mm)', flush=True)

    return {
        'targets': dissolve_objs,
        'floating_clothes': float_objs,
        'clock_ng': clock_ng,
        'gn_mods': gn_mods,
        'cs_mods': cs_mods,
        'float_mods': float_mods,
        'dissolve_color': tuple(dissolve_color[:3]),
        'center_w': center_w,
        'obj_h_w': obj_h_w,
        'target_vol_m3': target_vol_m3,
        'emulsion_scale': float(emulsion_scale),
        'volume_ratio_override': volume_ratio_override,
        'pool_z': float(pool_z),
        'floor_z': eff_floor_z,
        'name_prefix': name_prefix,
        'pool_mat': None,
        'fizz_mat': None,
        'schedule': {'f_start': 1, 'duration_frames': 120, 'curve': 'smooth'},
        '_logged_vol_ratio': False,
    }


def progress_at(handle, frame):
    """Evaluate the scheduled `DigestProgress` in [0, 1] at any scene `frame`.

    Supported `curve` modes:
      - 'smooth' (default): cubic Hermite smoothstep across full duration.
      - 'linear': constant rate.
      - 'accelerating': slow start, faster finish.
      - 'dialogue_slow_preliquid': 3-stage narrative pacing with a ~4-5x slower pre-liquid
        softening plateau (~72% of runtime spent moving p from 0.08 -> 0.68, e.g. ~10s of a
        14s shot) so a character can deliver dialogue before rapid final liquefaction.
    """
    sch = handle.get('schedule') or {'f_start': 1, 'duration_frames': 120, 'curve': 'smooth'}
    f0 = float(sch['f_start'])
    dur = max(1.0, float(sch['duration_frames']))
    u = max(0.0, min(1.0, (float(frame) - f0) / dur))
    curve = sch.get('curve', 'smooth')
    if curve == 'linear':
        return u
    elif curve == 'accelerating':
        return u * u * (2.0 - u) if u > 0.5 else (u ** 1.65)
    elif curve == 'dialogue_slow_preliquid':
        # Piecewise C1-smooth pacing:
        #   [0.00, 0.07] (~1.0s of 14s): intro settle, p: 0.00 -> 0.05
        #   [0.07, 0.79] (~10.0s of 14s): 4-5x slower pre-liquid softening/translucency crawl, p: 0.05 -> 0.44
        #                                 (keeps head/shoulders upright & readable for full dialogue!)
        #   [0.79, 1.00] (~3.0s of 14s): final submergence & liquefaction, p: 0.44 -> 1.00
        u1, u2 = float(sch.get('u_intro', 0.07)), float(sch.get('u_liquify', 0.79))
        p1, p2 = float(sch.get('p_intro', 0.05)), float(sch.get('p_preliquid_end', 0.44))
        if u <= u1:
            t = u / max(u1, 1e-6)
            return p1 * (t * t * (3.0 - 2.0 * t))
        elif u <= u2:
            t = (u - u1) / max(u2 - u1, 1e-6)
            return p1 + (p2 - p1) * (0.84 * t + 0.16 * (t * t * (3.0 - 2.0 * t)))
        else:
            t = (u - u2) / max(1.0 - u2, 1e-6)
            return p2 + (1.0 - p2) * (t * t * (3.0 - 2.0 * t))
    return u * u * (3.0 - 2.0 * u)


def schedule_digestion(handle, f_start=1, duration_frames=None, duration_s=None,
                       fps=30.0, curve='smooth', key_step=3):
    """Set a scene-controllable start frame & time-adjustable duration for digestion,
    and insert smooth keyframes across all attached geometry, smooth, and shader nodes."""
    if duration_frames is None:
        duration_frames = int(round((duration_s if duration_s is not None else 4.0) * float(fps)))
    duration_frames = max(2, int(duration_frames))
    f_start = int(f_start)
    f_end = f_start + duration_frames
    handle['schedule'] = {'f_start': f_start, 'duration_frames': duration_frames, 'curve': curve}

    # Anchor intact state before f_start
    if f_start > 1:
        key_progress(handle, 1, 0.0)
    key_progress(handle, f_start, 0.0)
    for fr in range(f_start + key_step, f_end, key_step):
        key_progress(handle, fr, progress_at(handle, fr))
    key_progress(handle, f_end, 1.0)
    print(f'[gulp_digest] Scheduled digestion: f_start={f_start}, duration={duration_frames}f ({duration_frames/float(fps):.2f}s), curve={curve}', flush=True)
    return f_start, f_end


def set_progress(handle, progress, pool_z=None, wave_time=0.0):
    """Set instantaneous `DigestProgress` in [0, 1] (and optional live `pool_z` & `wave_time` for floating clothes)."""
    p = max(0.0, min(1.0, float(progress)))
    val_node = handle['clock_ng'].nodes.get('DigestProgressVal')
    if val_node is not None:
        val_node.outputs[0].default_value = p
    if pool_z is not None:
        handle['pool_z'] = float(pool_z)
        z_node = handle['clock_ng'].nodes.get('DigestPoolZVal')
        if z_node is not None:
            z_node.outputs[0].default_value = float(pool_z)
    for o, gn, id_map in handle['gn_mods']:
        gn[id_map['DigestProgress']] = p
        if pool_z is not None:
            p_pool_loc = o.matrix_world.inverted() @ Vector((handle['center_w'][0], handle['center_w'][1], float(pool_z)))
            gn[id_map['PoolPtLocal']] = (float(p_pool_loc.x), float(p_pool_loc.y), float(p_pool_loc.z))
        # Once completely dissolved (p >= 0.985), hide multi-layer hair/mesh shells cleanly to avoid stacked-transparent shadow noise
        done_hide = (p >= 0.985)
        if o.hide_render != done_hide:
            o.hide_render = done_hide
        o.update_tag()
    for fo, fgn, fid in handle.get('float_mods', []):
        fgn[fid['DigestProgress']] = p
        fgn[fid['WaveTime']] = float(wave_time)
        if pool_z is not None:
            p_pool_loc = fo.matrix_world.inverted() @ Vector((handle['center_w'][0], handle['center_w'][1], float(pool_z)))
            fgn[fid['PoolPtLocal']] = (float(p_pool_loc.x), float(p_pool_loc.y), float(p_pool_loc.z))
        fo.update_tag()
    for o, cs in handle['cs_mods']:
        cs.factor = 0.85 * _sm(p / 0.72)


def key_progress(handle, frame, progress):
    """Insert keyframes for `DigestProgress` at `frame` across GN, softening, and shader clock."""
    p = max(0.0, min(1.0, float(progress)))
    val_node = handle['clock_ng'].nodes.get('DigestProgressVal')
    if val_node is not None:
        val_node.outputs[0].default_value = p
        val_node.outputs[0].keyframe_insert('default_value', frame=frame)
    for o, gn, id_map in handle['gn_mods']:
        sock_id = id_map['DigestProgress']
        gn[sock_id] = p
        gn.keyframe_insert(f'["{sock_id}"]', frame=frame)
    for o, cs in handle['cs_mods']:
        cs.factor = 0.85 * _sm(p / 0.72)
        cs.keyframe_insert('factor', frame=frame)


# ---------------------------------------------------------------------------
# 6. LOCALLY COUPLED GASTRIC POOL MATERIAL (VOLUME-SCALED OPACITY + COLOR!)
# ---------------------------------------------------------------------------
def make_coupled_digest_pool_material(dissolve_color=(0.24, 0.80, 0.68),
                                      base_amber=(0.95, 0.72, 0.24),
                                      crystal_clear=False,
                                      name='GULP_Digest_CoupledPool'):
    """Creates a <8-closure Cycles+EEVEE glassy amber gastric pool shader reading vertex
    attribute `bf_plume` (scaled by `V_obj / V_pool`!), smoothly shifting color, cloudiness,
    subsurface scattering, and syrupy viscosity locally around the dissolving object.
    When `crystal_clear=True`, mixes refractive water with transparent shadow & subtle camera
    transmission so submerged dissolving geometry and floating clothes remain 100% razor-clear!"""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    N, L = nt.nodes, nt.links.new
    N.clear()

    out = N.new('ShaderNodeOutputMaterial')
    bsdf = N.new('ShaderNodeBsdfPrincipled')

    if crystal_clear:
        # Crystal-clear golden-champagne water: transparent shadow rays illuminate submerged anatomy brightly,
        # while glassy Fresnel surface reflections + gentle champagne tint keep the liquid meniscus unmistakable!
        lp = N.new('ShaderNodeLightPath')
        tr_sh = N.new('ShaderNodeBsdfTransparent')
        tr_sh.inputs['Color'].default_value = (0.98, 0.91, 0.72, 1.0)
        fr = N.new('ShaderNodeFresnel'); fr.inputs['IOR'].default_value = 1.335
        cam_vis = N.new('ShaderNodeMapRange')
        cam_vis.inputs['From Min'].default_value = 0.0; cam_vis.inputs['From Max'].default_value = 1.0
        cam_vis.inputs['To Min'].default_value = 0.72; cam_vis.inputs['To Max'].default_value = 0.12
        L(fr.outputs['Fac'], cam_vis.inputs['Value'])
        sh_fac = N.new('ShaderNodeMath'); sh_fac.operation = 'MAXIMUM'
        L(lp.outputs['Is Shadow Ray'], sh_fac.inputs[0]); L(cam_vis.outputs['Result'], sh_fac.inputs[1])
        mx_out = N.new('ShaderNodeMixShader')
        L(sh_fac.outputs['Value'], mx_out.inputs['Fac'])
        L(bsdf.outputs['BSDF'], mx_out.inputs[1]); L(tr_sh.outputs['BSDF'], mx_out.inputs[2])
        L(mx_out.outputs['Shader'], out.inputs['Surface'])
    else:
        # Standard gastric pool: still allow pale-amber transparent shadow rays so pool doesn't go pitch-black!
        lp = N.new('ShaderNodeLightPath')
        tr_sh = N.new('ShaderNodeBsdfTransparent')
        tr_sh.inputs['Color'].default_value = (0.85, 0.64, 0.26, 1.0)
        mx_out = N.new('ShaderNodeMixShader')
        L(lp.outputs['Is Shadow Ray'], mx_out.inputs['Fac'])
        L(bsdf.outputs['BSDF'], mx_out.inputs[1]); L(tr_sh.outputs['BSDF'], mx_out.inputs[2])
        L(mx_out.outputs['Shader'], out.inputs['Surface'])

    attr = N.new('ShaderNodeAttribute')
    attr.attribute_name = 'bf_plume'

    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 34.0
    nz.inputs['Detail'].default_value = 5.0
    nz.inputs['Roughness'].default_value = 0.62
    L(tc.outputs['Object'], nz.inputs['Vector'])

    # Swirling cloudy filaments at the diffusion margin
    sw_m = N.new('ShaderNodeMath'); sw_m.operation = 'MULTIPLY_ADD'
    L(nz.outputs['Fac'], sw_m.inputs[0]); sw_m.inputs[1].default_value = 0.48; sw_m.inputs[2].default_value = 0.78
    pl_raw = N.new('ShaderNodeMath'); pl_raw.operation = 'MULTIPLY'
    L(attr.outputs['Fac'], pl_raw.inputs[0]); L(sw_m.outputs['Value'], pl_raw.inputs[1])
    pl = N.new('ShaderNodeClamp')
    L(pl_raw.outputs['Value'], pl.inputs['Value'])

    emul_col = (
        0.74 * dissolve_color[0] + 0.26 * base_amber[0],
        0.74 * dissolve_color[1] + 0.26 * base_amber[1],
        0.74 * dissolve_color[2] + 0.26 * base_amber[2],
        1.0,
    )
    mix_col = N.new('ShaderNodeMix'); mix_col.data_type = 'RGBA'
    mix_col.inputs['A'].default_value = (*base_amber[:3], 1.0)
    mix_col.inputs['B'].default_value = emul_col
    L(pl.outputs['Result'], mix_col.inputs['Factor'])
    L(mix_col.outputs['Result'], bsdf.inputs['Base Color'])

    # Transmission drops smoothly with `bf_plume`: 0.91 (clear amber) -> 0.14 (thick emulsion at pl=1.0)
    tr_map = N.new('ShaderNodeMapRange')
    tr_map.inputs['From Min'].default_value = 0.0; tr_map.inputs['From Max'].default_value = 1.0
    tr_map.inputs['To Min'].default_value = 0.91; tr_map.inputs['To Max'].default_value = 0.14
    L(pl.outputs['Result'], tr_map.inputs['Value'])
    L(tr_map.outputs['Result'], bsdf.inputs['Transmission Weight'])

    # Creamy colloidal SSS rises smoothly with `bf_plume`: 0.03 -> 0.50
    sss_map = N.new('ShaderNodeMapRange')
    sss_map.inputs['From Min'].default_value = 0.0; sss_map.inputs['From Max'].default_value = 1.0
    sss_map.inputs['To Min'].default_value = 0.03; sss_map.inputs['To Max'].default_value = 0.50
    L(pl.outputs['Result'], sss_map.inputs['Value'])
    L(sss_map.outputs['Result'], bsdf.inputs['Subsurface Weight'])
    bsdf.inputs['Subsurface Scale'].default_value = 0.014
    bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.78, 0.52)

    rgh_map = N.new('ShaderNodeMapRange')
    rgh_map.inputs['From Min'].default_value = 0.0; rgh_map.inputs['From Max'].default_value = 1.0
    rgh_map.inputs['To Min'].default_value = 0.020; rgh_map.inputs['To Max'].default_value = 0.078
    L(pl.outputs['Result'], rgh_map.inputs['Value'])
    L(rgh_map.outputs['Result'], bsdf.inputs['Roughness'])

    bmp_map = N.new('ShaderNodeMapRange')
    bmp_map.inputs['From Min'].default_value = 0.0; bmp_map.inputs['From Max'].default_value = 1.0
    bmp_map.inputs['To Min'].default_value = 0.035; bmp_map.inputs['To Max'].default_value = 0.16
    L(pl.outputs['Result'], bmp_map.inputs['Value'])
    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Distance'].default_value = 0.0022
    L(bmp_map.outputs['Result'], bmp.inputs['Strength'])
    L(nz.outputs['Fac'], bmp.inputs['Height'])
    L(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    bsdf.inputs['IOR'].default_value = 1.350
    bsdf.inputs['Coat Weight'].default_value = 1.0
    bsdf.inputs['Coat Roughness'].default_value = 0.014
    mix_em = N.new('ShaderNodeMix'); mix_em.data_type = 'RGBA'
    mix_em.inputs['A'].default_value = (0.55, 0.32, 0.05, 1.0)
    mix_em.inputs['B'].default_value = (emul_col[0] * 0.65, emul_col[1] * 0.65, emul_col[2] * 0.65, 1.0)
    L(pl.outputs['Result'], mix_em.inputs['Factor'])
    L(mix_em.outputs['Result'], bsdf.inputs['Emission Color'])
    bsdf.inputs['Emission Strength'].default_value = 0.026

    return mat


def make_effervescent_bubble_material(tint=(0.92, 0.98, 0.94), name='GULP_Digest_FizzBubble'):
    """Round glistening Fresnel micro-bubble material with Cycles shadow-ray transparency."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree; N, L = nt.nodes, nt.links.new
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    tr = N.new('ShaderNodeBsdfTransparent')
    gl = N.new('ShaderNodeBsdfPrincipled')
    gl.inputs['Base Color'].default_value = (*tint[:3], 1.0)
    gl.inputs['Roughness'].default_value = 0.025
    gl.inputs['Specular IOR Level'].default_value = 1.0
    gl.inputs['Coat Weight'].default_value = 1.0
    gl.inputs['Coat Roughness'].default_value = 0.012
    gl.inputs['Emission Color'].default_value = (*tint[:3], 1.0)
    gl.inputs['Emission Strength'].default_value = 0.045
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.25
    mx = N.new('ShaderNodeMixShader')
    L(lw.outputs['Fresnel'], mx.inputs['Fac']); L(tr.outputs[0], mx.inputs[1]); L(gl.outputs[0], mx.inputs[2])
    lp = N.new('ShaderNodeLightPath'); tr_s = N.new('ShaderNodeBsdfTransparent')
    mx_s = N.new('ShaderNodeMixShader')
    L(lp.outputs['Is Shadow Ray'], mx_s.inputs['Fac']); L(mx.outputs[0], mx_s.inputs[1]); L(tr_s.outputs[0], mx_s.inputs[2])
    L(mx_s.outputs[0], out.inputs['Surface'])
    return mat


# ---------------------------------------------------------------------------
# 7. BUILD COUPLED ZERO-LEAK GASTRIC POOL + VOLUME-SCALED DIFFUSION PLUME
# ---------------------------------------------------------------------------
def build_coupled_digest_pool(handle, col, center_pool, radius_x, radius_y, depth,
                              progress, frame=1, fps=30.0, bvh_in=None, z_min_floor=None,
                              target_xy=None, r_core=0.018, r_spread=0.075,
                              mound_height=0.0045, seed=909):
    """Build a zero-leak BioFluidFX gastric pool whose surface mesh carries vertex attribute
    `bf_plume` (automatically capped by the target-to-pool volume ratio `V_obj / V_pool`!),
    shifting local color, opacity, viscosity, and meniscus height + fizzing micro-bubbles."""
    GBF.clear_collection_meshes(col)
    p = max(0.0, min(1.0, float(progress)))
    t_s = (frame - 1) / float(fps)
    cx, cy, cz = float(center_pool[0]), float(center_pool[1]), float(center_pool[2])
    if target_xy is None:
        tx, ty = float(handle['center_w'][0]), float(handle['center_w'][1])
    else:
        tx, ty = float(target_xy[0]), float(target_xy[1])

    # Compute physically scaled volume ratio V_obj / V_pool -> peak emulsion concentration!
    pool_vol_m3 = math.pi * float(radius_x) * float(radius_y) * float(depth) * 0.68
    if handle.get('volume_ratio_override') is not None:
        vol_ratio = float(handle['volume_ratio_override'])
    else:
        vol_ratio = float(handle.get('target_vol_m3', 0.0001)) / max(pool_vol_m3, 1e-6)
    # Calibrated non-linear Beer-Lambert-like saturation curve:
    #   tiny mint (vol_ratio ~ 0.005..0.012)  -> plume_max ~ 0.24..0.34 (delicate localized swirl!)
    #   human-sized (vol_ratio ~ 0.035..0.075)  -> plume_max ~ 0.44..0.54 (translucent rosy-amber!)
    #   large rat (vol_ratio ~ 0.16..0.35+)   -> plume_max ~ 0.76..0.90 (thick turbid emulsion!)
    if handle.get('emulsion_scale', 1.0) <= 1e-4:
        plume_max = 0.0
    else:
        plume_max = float(np.clip((0.12 + 1.48 * (vol_ratio ** 0.56)) * handle.get('emulsion_scale', 1.0), 0.14, 0.92))
    if not handle.get('_logged_vol_ratio'):
        handle['_logged_vol_ratio'] = True
        print(f"[gulp_digest] Volume coupling: V_obj={handle.get('target_vol_m3',0)*1e6:.1f} cm^3, "
              f"V_pool={pool_vol_m3*1e6:.1f} cm^3 -> ratio={vol_ratio:.4f} -> peak plume={plume_max:.2f}", flush=True)

    if handle.get('pool_mat') is None:
        handle['pool_mat'] = make_coupled_digest_pool_material(
            dissolve_color=handle['dissolve_color'],
            name=f"{handle['name_prefix']}_CoupledPool",
        )
    if handle.get('fizz_mat') is None:
        dc = handle['dissolve_color']
        ftint = (0.55 + 0.45 * dc[0], 0.55 + 0.45 * dc[1], 0.55 + 0.45 * dc[2])
        handle['fizz_mat'] = make_effervescent_bubble_material(
            tint=ftint, name=f"{handle['name_prefix']}_FizzBubble"
        )
    if handle.get('amb_bub_mat') is None:
        handle['amb_bub_mat'] = make_effervescent_bubble_material(
            tint=(1.0, 0.92, 0.72), name=f"{handle['name_prefix']}_AmbBubble"
        )

    plume_strength = plume_max * _sm((p - 0.04) / 0.48)
    r_plume = r_core + r_spread * (p ** 0.78) * (0.75 + 0.45 * plume_max)

    def eval_plume(x, y):
        if plume_strength <= 1e-4:
            return 0.0
        dx, dy = x - tx, y - ty
        dist = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        swirl = 1.0 + 0.26 * math.sin(3.0 * ang + 2.2 * p + 0.4 * t_s) + 0.15 * math.cos(5.0 * ang - 3.6 * p)
        eff_r = max(0.008, r_plume * swirl)
        u = dist / eff_r
        if u >= 1.15:
            return 0.0
        fall = _sm(1.0 - (u / 1.15) ** 1.55)
        return float(min(plume_max, plume_strength * fall))

    def wave_z(x, y):
        pl = eval_plume(x, y)
        rx = (x - cx) / max(radius_x, 1e-4)
        ry = (y - cy) / max(radius_y, 1e-4)
        r = math.hypot(rx, ry)
        visc_damp = 1.0 - 0.72 * pl * p
        w_fast = visc_damp * (
            0.0018 * math.sin(24.0 * x + 2.9 * t_s) * math.cos(21.0 * y - 2.3 * t_s)
            + 0.0011 * math.sin(38.0 * x - 29.0 * y + 3.4 * t_s)
        )
        w_slow = 0.0016 * pl * math.sin(14.0 * (x - tx) + 1.1 * t_s) * math.cos(14.0 * (y - ty) - 0.9 * t_s)
        mound_env = math.sin(math.pi * min(1.0, p)) ** 0.75 if 0.0 < p < 1.0 else 0.0
        mound = mound_height * (pl ** 1.15) * mound_env
        men = 0.0038 * (r ** 3.2)
        return cz + w_fast + w_slow + mound + men, pl

    bm = bmesh.new()
    n_rad, n_ang, n_sk = 22, 44, 5
    z0, _ = wave_z(cx, cy)
    v_ctr = bm.verts.new((cx, cy, z0))
    rings = []
    for ir in range(1, n_rad + 1):
        frac = (ir / float(n_rad)) ** 1.05
        ring = []
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            px = cx + radius_x * frac * math.cos(ang)
            py = cy + radius_y * frac * math.sin(ang)
            pz, _ = wave_z(px, py)
            ring.append(bm.verts.new((px, py, pz)))
        rings.append(ring)

    for ia in range(n_ang):
        bm.faces.new((v_ctr, rings[0][ia], rings[0][(ia + 1) % n_ang]))
    for ir in range(len(rings) - 1):
        for ia in range(n_ang):
            ja = (ia + 1) % n_ang
            bm.faces.new((rings[ir][ia], rings[ir + 1][ia], rings[ir + 1][ja], rings[ir][ja]))

    skirt = [rings[-1]]
    for ks in range(1, n_sk + 1):
        fs = ks / float(n_sk)
        rt = math.sqrt(max(0.10, 1.0 - 0.85 * (fs ** 1.7)))
        sring = []
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            px = cx + radius_x * rt * math.cos(ang)
            py = cy + radius_y * rt * math.sin(ang)
            sring.append(bm.verts.new((px, py, cz - depth * fs)))
        skirt.append(sring)
    for ks in range(n_sk):
        for ia in range(n_ang):
            ja = (ia + 1) % n_ang
            bm.faces.new((skirt[ks][ia], skirt[ks + 1][ia], skirt[ks + 1][ja], skirt[ks][ja]))
    v_bot = bm.verts.new((cx, cy, cz - depth))
    for ia in range(n_ang):
        ja = (ia + 1) % n_ang
        bm.faces.new((v_bot, skirt[-1][ja], skirt[-1][ia]))

    if bvh_in is not None:
        for _ in range(2):
            for v in bm.verts:
                pw = v.co.copy()
                if z_min_floor is not None and pw.z < z_min_floor + 0.004:
                    pw.z = z_min_floor + 0.004
                loc, nrm, _, _ = bvh_in.find_nearest(pw)
                if loc is not None and (pw - loc).dot(nrm) < 0.0045:
                    pw = loc + nrm * 0.0045
                v.co = pw
            bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=0.38, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True

    me_p = bpy.data.meshes.new(f"{handle['name_prefix']}_Pool_f{frame:03d}")
    bm.to_mesh(me_p)
    bm.free()

    pl_attr = me_p.attributes.new('bf_plume', 'FLOAT', 'POINT')
    pl_vals = [eval_plume(v.co.x, v.co.y) for v in me_p.vertices]
    pl_attr.data.foreach_set('value', pl_vals)

    me_p.materials.append(handle['pool_mat'])
    po = bpy.data.objects.new(f"{handle['name_prefix']}_Pool_f{frame:03d}", me_p)
    col.objects.link(po)
    sub_p = po.modifiers.new('PoolSmooth', 'SUBSURF')
    sub_p.levels = 1
    sub_p.render_levels = 2

    # Ambient static round micro-bubbles across the glassy amber surface
    rng_a = np.random.default_rng(seed)
    bm_a = bmesh.new()
    for _ in range(180):
        ang = rng_a.uniform(0.0, 2.0 * math.pi)
        rr = math.sqrt(rng_a.uniform(0.02, 0.84))
        px = cx + radius_x * rr * math.cos(ang)
        py = cy + radius_y * rr * math.sin(ang)
        rad = float(rng_a.uniform(0.00045, 0.00135))
        pz, _ = wave_z(px, py)
        pt = Vector((px, py, pz + rad * 0.18))
        if bvh_in is not None:
            loc, nrm, _, _ = bvh_in.find_nearest(pt)
            if loc is None or (pt - loc).dot(nrm) < 0.005:
                continue
        m_tr = Matrix.Translation(pt) @ Matrix.Diagonal((rad, rad, rad * 0.62, 1.0))
        bmesh.ops.create_icosphere(bm_a, subdivisions=2, radius=1.0, matrix=m_tr)
    for f in bm_a.faces:
        f.smooth = True
    me_a = bpy.data.meshes.new(f"{handle['name_prefix']}_AmbBub_f{frame:03d}")
    bm_a.to_mesh(me_a); bm_a.free()
    me_a.materials.append(handle['amb_bub_mat'])
    ao = bpy.data.objects.new(f"{handle['name_prefix']}_AmbBub_f{frame:03d}", me_a)
    ao.visible_shadow = False
    col.objects.link(ao)

    # Active effervescent fizz micro-bubbles scaled smoothly with volume & digestion progress!
    fizz_env = math.sin(math.pi * max(0.0, min(1.0, (p - 0.05) / 0.92))) ** 0.7 if p > 0.05 else 0.0
    n_fizz = int(round((140 + 140 * plume_max) * fizz_env))
    if n_fizz > 4:
        rng_f = np.random.default_rng(seed + 1000)
        bm_f = bmesh.new()
        r_ring = max(0.012, r_plume * 0.64)
        for j in range(n_fizz):
            ang = rng_f.uniform(0.0, 2.0 * math.pi) + 0.18 * t_s * (1 if j % 2 == 0 else -1)
            rr = r_ring * (rng_f.uniform(0.05, 1.0) ** 0.75)
            px = tx + rr * math.cos(ang)
            py = ty + rr * math.sin(ang)
            phase = (rng_f.uniform(0.0, 1.0) + t_s * rng_f.uniform(0.35, 0.85)) % 1.0
            rad_base = float(rng_f.uniform(0.00045, 0.00175))
            rad = rad_base * math.sin(math.pi * phase) ** 0.45 * (0.65 + 0.55 * fizz_env)
            if rad < 0.00025:
                continue
            pz, _ = wave_z(px, py)
            lift = rad * 0.35 + (0.0032 * phase * fizz_env if (j % 5 == 0) else 0.0)
            pt = Vector((px, py, pz + lift))
            if bvh_in is not None:
                loc, nrm, _, _ = bvh_in.find_nearest(pt)
                if loc is None or (pt - loc).dot(nrm) < 0.004:
                    continue
            m_tr = Matrix.Translation(pt) @ Matrix.Diagonal((rad, rad, rad * 0.78, 1.0))
            bmesh.ops.create_icosphere(bm_f, subdivisions=2, radius=1.0, matrix=m_tr)
        for f in bm_f.faces:
            f.smooth = True
        me_f = bpy.data.meshes.new(f"{handle['name_prefix']}_FizzBub_f{frame:03d}")
        bm_f.to_mesh(me_f); bm_f.free()
        me_f.materials.append(handle['fizz_mat'])
        fo = bpy.data.objects.new(f"{handle['name_prefix']}_FizzBub_f{frame:03d}", me_f)
        fo.visible_shadow = False
        col.objects.link(fo)

    return po
