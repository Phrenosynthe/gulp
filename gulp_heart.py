"""gulp_heart.py -- Optional Anatomical 4-Chamber Beating Heart Module for Gulp
(Blender 5.1+ Cycles & EEVEE -- Gemini 4 Neon, Dec 2, 2026).

Builds a glossy, vascular, anatomically sculpted 4-chamber human heart directly inside any
character's left mediastinum (or standalone studio showcase) with:
  1. Sculpted 4-chamber procedural anatomy (zero external files, 100% shareable):
     - Asymmetric muscular Left & Right Ventricles with anterior interventricular sulcus & apex
     - Left & Right Atria with scalloped auricular appendages
     - Ascending Aorta & Aortic Arch (with brachiocephalic, carotid, and subclavian stubs),
       Pulmonary Trunk sweeping obliquely across the aortic root, and Superior/Inferior Vena Cava
     - 3D raised epicardial Coronary Artery Tree (LAD, circumflex, RCA + diagonal branches)
  2. Seamless 1024x1024 procedural wet myocardial fiber + epicardial sub-fat + capillary shader
  3. Physiologically grounded Cardiac Cycle Geometry Nodes solver (`eval_heartbeat`):
     - Atrial systole (upper chamber kick)
     - Ventricular systole ("LUB"): true helical myocardial apex twist (~11 deg wringing!) +
       radial inward contraction + longitudinal base-to-apex shortening
     - Great-vessel systolic pressure pulse (aortic arch & pulmonary trunk visibly swell on ejection!)
     - Diastolic elastic recoil + subtle dicrotic notch ("DUB")
     - Live tunable BPM (constant OR smoothly accelerating curve, e.g. 64 BPM resting -> 142 BPM racing!)
     - Optional crimson bio-electric SA->AV->Purkinje conduction glow synced with Gulp power surges!
  4. Optional coupled external left-precordial chest thump (`couple_chest_thump`) on character skin
  5. Built-in S1/S2 ("lub-dub") heartbeat WAV synthesizer locked to the exact beat phase!
"""
import math
import wave
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from .gulp_common import smoothstep as _sm, gauss as _gauss
from . import gulp_common as GC






# ---------------------------------------------------------------------------
# 1. PROCEDURAL 1024x1024 MYOCARDIAL FIBER + EPICARDIAL FAT + CAPILLARY TEXTURE
# ---------------------------------------------------------------------------
def _make_myocardium_material(name='GULP_Heart_Myocardium_Mat', conduction_clock=None):
    old = bpy.data.materials.get(name)
    if old is not None:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    N, L = nt.nodes, nt.links.new
    N.clear()

    out = N.new('ShaderNodeOutputMaterial')
    bsdf = N.new('ShaderNodeBsdfPrincipled')
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Read vertex attributes: `ht_part` (0=ventricle, 1=atrium, 2=aorta/pulm, 3=vena cava, 4=coronary artery, 5=fat sulcus)
    att_part = N.new('ShaderNodeAttribute'); att_part.attribute_name = 'ht_part'
    att_sulc = N.new('ShaderNodeAttribute'); att_sulc.attribute_name = 'ht_sulcus'
    att_s    = N.new('ShaderNodeAttribute'); att_s.attribute_name = 'ht_s'
    tc = N.new('ShaderNodeTexCoord')

    # Helical spiral myocardial muscle striations
    mp = N.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (18.0, 18.0, 6.0)
    mp.inputs['Rotation'].default_value = (0.35, 0.25, 0.55)
    L(tc.outputs['Object'], mp.inputs['Vector'])

    fib = N.new('ShaderNodeTexNoise')
    fib.inputs['Scale'].default_value = 4.2; fib.inputs['Detail'].default_value = 7.0
    fib.inputs['Roughness'].default_value = 0.62
    L(mp.outputs['Vector'], fib.inputs['Vector'])

    mot = N.new('ShaderNodeTexNoise')
    mot.inputs['Scale'].default_value = 24.0; mot.inputs['Detail'].default_value = 5.0
    L(tc.outputs['Object'], mot.inputs['Vector'])

    # Fine organically domain-warped surface microvascular capillary web (zero straight geometric cells!)
    w_nz = N.new('ShaderNodeTexNoise'); w_nz.inputs['Scale'].default_value = 32.0; w_nz.inputs['Detail'].default_value = 6.0
    L(tc.outputs['Object'], w_nz.inputs['Vector'])
    w_pos = N.new('ShaderNodeMix'); w_pos.data_type = 'VECTOR'; w_pos.inputs['Factor'].default_value = 0.022
    L(tc.outputs['Object'], w_pos.inputs['A']); L(w_nz.outputs['Color'], w_pos.inputs['B'])
    cap = N.new('ShaderNodeTexVoronoi'); cap.feature = 'DISTANCE_TO_EDGE'
    cap.inputs['Scale'].default_value = 72.0
    L(w_pos.outputs['Result'], cap.inputs['Vector'])
    cap_mr = N.new('ShaderNodeMapRange')
    cap_mr.inputs['From Min'].default_value = 0.0; cap_mr.inputs['From Max'].default_value = 0.045
    cap_mr.inputs['To Min'].default_value = 1.0; cap_mr.inputs['To Max'].default_value = 0.0
    L(cap.outputs['Distance'], cap_mr.inputs['Value'])

    # Rich photorealistic deep oxblood-crimson myocardium (not pale plastic!)
    c_myo = N.new('ShaderNodeMix'); c_myo.data_type = 'RGBA'
    c_myo.inputs['A'].default_value = (0.14, 0.012, 0.015, 1.0)
    c_myo.inputs['B'].default_value = (0.28, 0.032, 0.030, 1.0)
    L(fib.outputs['Fac'], c_myo.inputs['Factor'])

    # Subtle warm-amber epicardial sub-fat nestled specifically along the interventricular sulcus!
    c_fat = N.new('ShaderNodeMix'); c_fat.data_type = 'RGBA'
    c_fat.inputs['B'].default_value = (0.58, 0.36, 0.14, 1.0)
    fat_w = N.new('ShaderNodeMath'); fat_w.operation = 'MULTIPLY'
    L(att_sulc.outputs['Fac'], fat_w.inputs[0]); L(mot.outputs['Fac'], fat_w.inputs[1])
    fat_s = N.new('ShaderNodeMath'); fat_s.operation = 'MULTIPLY'
    L(fat_w.outputs[0], fat_s.inputs[0]); fat_s.inputs[1].default_value = 0.72
    L(fat_s.outputs[0], c_fat.inputs['Factor'])
    L(c_myo.outputs['Result'], c_fat.inputs['A'])

    # Part palette: Atria (deep burgundy `part==1`), Great Arteries (muted elastic salmon-tan `part==2`),
    # Vena Cava (deep dusky venous plum `part==3`), Epicardial Coronaries (rich dark arterial red `part==4`)
    def _part_mask(val, tol=0.25):
        sub = N.new('ShaderNodeMath'); sub.operation = 'SUBTRACT'
        L(att_part.outputs['Fac'], sub.inputs[0]); sub.inputs[1].default_value = float(val)
        ab = N.new('ShaderNodeMath'); ab.operation = 'ABSOLUTE'; L(sub.outputs[0], ab.inputs[0])
        mr = N.new('ShaderNodeMapRange'); mr.clamp = True
        mr.inputs['From Min'].default_value = tol; mr.inputs['From Max'].default_value = 0.0
        mr.inputs['To Min'].default_value = 0.0; mr.inputs['To Max'].default_value = 1.0
        L(ab.outputs[0], mr.inputs['Value'])
        return mr.outputs['Result']

    m_atr = _part_mask(1.0)
    m_art = _part_mask(2.0)
    m_ven = _part_mask(3.0)
    m_cor = _part_mask(4.0)

    c1 = N.new('ShaderNodeMix'); c1.data_type = 'RGBA'
    c1.inputs['B'].default_value = (0.10, 0.010, 0.018, 1.0)  # deep venous-toned atria
    L(m_atr, c1.inputs['Factor']); L(c_fat.outputs['Result'], c1.inputs['A'])

    c2 = N.new('ShaderNodeMix'); c2.data_type = 'RGBA'
    c2.inputs['B'].default_value = (0.42, 0.14, 0.12, 1.0)    # realistic warm elastic aorta & pulmonary trunk
    L(m_art, c2.inputs['Factor']); L(c1.outputs['Result'], c2.inputs['A'])

    c3 = N.new('ShaderNodeMix'); c3.data_type = 'RGBA'
    c3.inputs['B'].default_value = (0.09, 0.06, 0.14, 1.0)    # dark dusky venous vena cava
    L(m_ven, c3.inputs['Factor']); L(c2.outputs['Result'], c3.inputs['A'])

    c4 = N.new('ShaderNodeMix'); c4.data_type = 'RGBA'
    c4.inputs['B'].default_value = (0.48, 0.018, 0.018, 1.0)  # deep crimson epicardial coronaries
    L(m_cor, c4.inputs['Factor']); L(c3.outputs['Result'], c4.inputs['A'])

    # Subtle dark capillary tint across myocardium
    c5 = N.new('ShaderNodeMix'); c5.data_type = 'RGBA'
    c5.inputs['B'].default_value = (0.06, 0.005, 0.008, 1.0)
    cm_sc = N.new('ShaderNodeMath'); cm_sc.operation = 'MULTIPLY'
    L(cap_mr.outputs['Result'], cm_sc.inputs[0]); cm_sc.inputs[1].default_value = 0.28
    L(cm_sc.outputs[0], c5.inputs['Factor']); L(c4.outputs['Result'], c5.inputs['A'])
    L(c5.outputs['Result'], bsdf.inputs['Base Color'])

    # Realistic moist epicardial tissue sheen (not hard plastic!)
    bsdf.inputs['Roughness'].default_value = 0.30
    bsdf.inputs['Specular IOR Level'].default_value = 0.45
    bsdf.inputs['Coat Weight'].default_value = 0.34
    bsdf.inputs['Coat Roughness'].default_value = 0.16
    bsdf.inputs['Subsurface Weight'].default_value = 0.22
    bsdf.inputs['Subsurface Scale'].default_value = 0.005
    bsdf.inputs['Subsurface Radius'].default_value = (0.95, 0.16, 0.12)

    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = 0.34; bmp.inputs['Distance'].default_value = 0.0018
    L(fib.outputs['Fac'], bmp.inputs['Height'])
    L(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    # Optional live SA->AV->Purkinje bio-electric conduction glow along `ht_s` (0=top SA node -> 1=apex)!
    if conduction_clock is not None:
        cg = N.new('ShaderNodeGroup'); cg.node_tree = conduction_clock
        ds = N.new('ShaderNodeMath'); ds.operation = 'SUBTRACT'
        L(att_s.outputs['Fac'], ds.inputs[0]); L(cg.outputs['CondPos'], ds.inputs[1])
        dn = N.new('ShaderNodeMath'); dn.operation = 'DIVIDE'
        L(ds.outputs[0], dn.inputs[0]); dn.inputs[1].default_value = 0.18
        d2 = N.new('ShaderNodeMath'); d2.operation = 'POWER'
        L(dn.outputs[0], d2.inputs[0]); d2.inputs[1].default_value = 2.0
        g_a = N.new('ShaderNodeMath'); g_a.operation = 'MULTIPLY'
        g_a.inputs[0].default_value = -0.5; L(d2.outputs[0], g_a.inputs[1])
        g_w = N.new('ShaderNodeMath'); g_w.operation = 'EXPONENT'; L(g_a.outputs[0], g_w.inputs[0])

        # Brighten along coronary/Purkinje capillary web!
        web = N.new('ShaderNodeMath'); web.operation = 'MULTIPLY_ADD'
        L(cap_mr.outputs['Result'], web.inputs[0]); web.inputs[1].default_value = 1.6; web.inputs[2].default_value = 0.35
        em1 = N.new('ShaderNodeMath'); em1.operation = 'MULTIPLY'
        L(g_w.outputs[0], em1.inputs[0]); L(web.outputs[0], em1.inputs[1])
        em2 = N.new('ShaderNodeMath'); em2.operation = 'MULTIPLY'
        L(em1.outputs[0], em2.inputs[0]); L(cg.outputs['CondGlow'], em2.inputs[1])

        bsdf.inputs['Emission Color'].default_value = (1.0, 0.06, 0.04, 1.0)
        L(em2.outputs[0], bsdf.inputs['Emission Strength'])

    return mat


def _get_or_create_heart_clock(name='GULP_Heart_Clock'):
    return GC.value_clock(name, [(s, s + '_Val', 0.0) for s in ('CondPos', 'CondGlow')])


# ---------------------------------------------------------------------------
# 2. ANATOMICAL 4-CHAMBER HUMAN HEART MESH BUILDER (PURE BMESH, ZERO ASSETS)
# ---------------------------------------------------------------------------
def _add_tube_to_bm(bm, pts, radii, n_seg, part_id, sulcus_val=0.0, s_base=0.0, s_span=1.0,
                    cap_start=False, cap_end=False, attr_buf=None, rad_override=None):
    pts = np.asarray(pts, dtype=np.float64)
    n_p = len(pts)
    T = np.zeros_like(pts)
    T[0] = pts[1] - pts[0]; T[-1] = pts[-1] - pts[-2]; T[1:-1] = pts[2:] - pts[:-2]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)
    N = np.zeros_like(pts)
    ref = np.array([1.0, 0.0, 0.0]) if abs(T[0, 0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    n0 = np.cross(T[0], ref); n0 /= max(np.linalg.norm(n0), 1e-8); N[0] = n0
    for i in range(1, n_p):
        proj = N[i - 1] - T[i] * float(np.dot(N[i - 1], T[i]))
        nm = float(np.linalg.norm(proj))
        N[i] = proj / nm if nm > 1e-6 else N[i - 1]
    B = np.cross(T, N)

    rings = []
    for i in range(n_p):
        u = i / float(max(1, n_p - 1))
        r = float(radii[i])
        ring = []
        for j in range(n_seg):
            th = 2.0 * math.pi * j / float(n_seg)
            rad_v = math.cos(th) * N[i] + math.sin(th) * B[i]
            co = pts[i] + r * rad_v
            v = bm.verts.new(Vector(co))
            ring.append(v)
            if attr_buf is not None:
                attr_buf['ht_part'].append(float(part_id))
                attr_buf['ht_sulcus'].append(float(sulcus_val))
                attr_buf['ht_s'].append(float(s_base + s_span * u))
                r_use = tuple(rad_override[i]) if rad_override is not None else tuple(rad_v)
                attr_buf['ht_rad'].append(r_use)
        rings.append(ring)
    for i in range(n_p - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            f.smooth = True
    if cap_start:
        f = bm.faces.new(list(reversed(rings[0]))); f.smooth = True
    if cap_end:
        f = bm.faces.new(rings[-1]); f.smooth = True


def build_anatomical_heart(location=(0.0, 0.0, 0.0), scale=1.0, name='GULP_Beating_Heart',
                           power_absorbed=False, collection=None):
    """Build a realistic, glossy, vascular 4-chamber human heart (~11.5 cm tall at `scale=1.0`,
    anatomically tilted with apex pointing inferior-anterior-left!) plus a live Cardiac Cycle
    Geometry Nodes deformer driven by `eval_heartbeat(...)`."""
    bm = bmesh.new()
    ab = dict(ht_part=[], ht_sulcus=[], ht_s=[], ht_rad=[])

    # Local heart coordinates (meters at scale=1.0):
    #   +Z = superior (towards aortic arch / head)
    #   -Y = anterior (towards sternum / chest front)
    #   +X = anatomical LEFT (so apex leans +X, -Y, -Z!)
    #
    # 1. Sculpted Ventricular Mass (asymmetric LV + crescentic anterior RV + oblique anterior
    #    interventricular sulcus + tilted cardiac apex!)
    n_lat, n_lon = 46, 54
    v_grid = []
    for i in range(n_lat + 1):
        # v in [0 (superior base / AV groove) .. 1 (pointed left-anterior apex)]
        v = i / float(n_lat)
        # Ventricular centerline curves down & anterior-left toward apex
        cx = -0.004 + 0.026 * (v ** 1.25)
        cy =  0.005 - 0.018 * (v ** 1.15)
        cz =  0.030 - 0.088 * v
        # Base-to-apex plump muscular taper (fullest at upper-mid myocardium v=0.28, rounded apex v=1.0)
        env = math.sin(max(0.01, min(0.99, v)) * math.pi) ** 0.58 * (1.0 - 0.30 * (v ** 1.8))
        if i == 0:
            env = 0.04
        elif i == n_lat:
            env = 0.02

        ring = []
        for j in range(n_lon):
            th = 2.0 * math.pi * j / float(n_lon)  # 0=+X(left LV), pi/2=+Y(post), pi=-X(right RV), 3pi/2=-Y(ant)
            # Elliptical cross-section + muscular LV lateral fullness + RV anterior bulge
            rx = 0.043 * env
            ry = 0.036 * env
            # Anterior interventricular sulcus groove running obliquely from superior-right-ant toward apex!
            th_sulc = -0.52 * math.pi + 0.28 * (v - 0.35)
            d_th_a = math.atan2(math.sin(th - th_sulc), math.cos(th - th_sulc))
            sulc_a = math.exp(-0.5 * (d_th_a / 0.16) ** 2) * math.sin(math.pi * v)
            # Posterior interventricular groove
            th_psulc = 0.55 * math.pi - 0.15 * (v - 0.35)
            d_th_p = math.atan2(math.sin(th - th_psulc), math.cos(th - th_psulc))
            sulc_p = math.exp(-0.5 * (d_th_p / 0.18) ** 2) * math.sin(math.pi * v)
            sulc = min(1.0, sulc_a + 0.75 * sulc_p)

            # Subtle organic ventricular contour lobes (RV slightly flatter anterior-right, LV thick rounded left)
            lobe = 1.0 + 0.08 * math.cos(th - 0.25) - 0.095 * sulc
            ux = math.cos(th)
            uy = math.sin(th)
            px = cx + rx * lobe * ux
            py = cy + ry * lobe * uy
            pz = cz + 0.004 * math.sin(th) * env
            vert = bm.verts.new(Vector((px, py, pz)))
            ring.append(vert)

            rad = Vector((ux, uy, -0.18 * (v - 0.5))).normalized()
            ab['ht_part'].append(0.0)
            ab['ht_sulcus'].append(float(sulc))
            ab['ht_s'].append(float(0.20 + 0.80 * v))
            ab['ht_rad'].append((rad.x, rad.y, rad.z))
        v_grid.append(ring)

    for i in range(n_lat):
        r0, r1 = v_grid[i], v_grid[i + 1]
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            f = bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            f.smooth = True

    # 2. Right & Left Atria (superior-posterior chambers with scalloped auricular appendages!)
    def _add_atrium(ctr, rad_xyz, s_val=0.10):
        nu, nv = 24, 18
        ag = []
        for iv in range(nv + 1):
            phi = math.pi * iv / float(nv)
            ring = []
            for iu in range(nu):
                th = 2.0 * math.pi * iu / float(nu)
                # Subtle scalloped pectinate contour
                sc_w = 1.0 + 0.06 * math.sin(th * 5.0) * math.sin(phi)
                ux = math.sin(phi) * math.cos(th)
                uy = math.sin(phi) * math.sin(th)
                uz = math.cos(phi)
                co = (
                    ctr[0] + rad_xyz[0] * sc_w * ux,
                    ctr[1] + rad_xyz[1] * sc_w * uy,
                    ctr[2] + rad_xyz[2] * uz,
                )
                ring.append(bm.verts.new(Vector(co)))
                ab['ht_part'].append(1.0)
                ab['ht_sulcus'].append(0.08)
                ab['ht_s'].append(float(s_val))
                ab['ht_rad'].append((ux, uy, uz))
            ag.append(ring)
        for iv in range(nv):
            for iu in range(nu):
                iun = (iu + 1) % nu
                f = bm.faces.new((ag[iv][iu], ag[iv + 1][iu], ag[iv + 1][iun], ag[iv][iun]))
                f.smooth = True

    _add_atrium((-0.024,  0.004, 0.032), (0.024, 0.022, 0.024), s_val=0.05)  # Right Atrium (SA node!)
    _add_atrium(( 0.016,  0.020, 0.034), (0.023, 0.020, 0.021), s_val=0.10)  # Left Atrium

    # 3. Great Vessels:
    # 3a. Ascending Aorta & Aortic Arch curving superiorly, left, and posteriorly!
    aorta_pts = []
    for k in range(28):
        u = k / 27.0
        if u < 0.45:
            t = u / 0.45
            p = (-0.004 - 0.008 * t, -0.004 - 0.002 * t, 0.022 + 0.044 * t)
        else:
            t = (u - 0.45) / 0.55
            ang = math.pi * t
            p = (-0.012 + 0.014 * (1.0 - math.cos(ang)),
                 -0.006 + 0.024 * (1.0 - math.cos(ang * 0.85)),
                  0.066 + 0.016 * math.sin(ang) - 0.045 * max(0.0, t - 0.5))
        aorta_pts.append(p)
    _add_tube_to_bm(bm, aorta_pts, np.full(28, 0.0125), 20, part_id=2.0, s_base=0.18, s_span=0.12,
                    cap_start=True, cap_end=True, attr_buf=ab)

    # 3 arch branch stubs (brachiocephalic, left common carotid, left subclavian)
    for bx, by, bz, dx, dy, r_br in (
        (-0.008, -0.002, 0.077, -0.007, -0.002, 0.0048),
        ( 0.002,  0.005, 0.081,  0.002,  0.001, 0.0040),
        ( 0.010,  0.014, 0.078,  0.007,  0.004, 0.0042),
    ):
        bpts = [(bx + dx * t, by + dy * t, bz + 0.018 * t) for t in np.linspace(0.0, 1.0, 8)]
        _add_tube_to_bm(bm, bpts, np.full(8, r_br), 12, part_id=2.0, s_base=0.22, s_span=0.05,
                        cap_end=True, attr_buf=ab)

    # 3b. Pulmonary Trunk sweeping obliquely from deep inside the RV outflow tract across the aortic root!
    pulm_pts = [
        (-0.010 + 0.024 * (t ** 1.1), -0.011 + 0.012 * (t ** 1.3), 0.010 + 0.048 * t)
        for t in np.linspace(0.0, 1.0, 18)
    ]
    _add_tube_to_bm(bm, pulm_pts, np.full(18, 0.0108), 18, part_id=2.0, s_base=0.18, s_span=0.10,
                    cap_start=True, cap_end=True, attr_buf=ab)
    # Left & right pulmonary branch stubs
    p_top = np.array(pulm_pts[-1])
    for side in (-1.0, 1.0):
        pb = [tuple(p_top + np.array([side * 0.022 * t, 0.010 * t, 0.002 * t])) for t in np.linspace(0.0, 1.0, 8)]
        _add_tube_to_bm(bm, pb, np.full(8, 0.0072), 14, part_id=2.0, s_base=0.22, s_span=0.05,
                        cap_end=True, attr_buf=ab)

    # 3c. Superior & Inferior Vena Cava entering the right atrium!
    svc_pts = [(-0.028 - 0.003 * t, 0.006, 0.042 + 0.036 * t) for t in np.linspace(0.0, 1.0, 12)]
    _add_tube_to_bm(bm, svc_pts, np.full(12, 0.0092), 16, part_id=3.0, s_base=0.04, s_span=0.04,
                    cap_end=True, attr_buf=ab)
    ivc_pts = [(-0.026, 0.016, 0.012 - 0.034 * t) for t in np.linspace(0.0, 1.0, 10)]
    _add_tube_to_bm(bm, ivc_pts, np.full(10, 0.0095), 14, part_id=3.0, s_base=0.08, s_span=0.04,
                    cap_end=True, attr_buf=ab)

    # 4. 3D Raised Epicardial Coronary Artery Tree (LAD descending anterior sulcus + diagonals + RCA!)
    # Store VENTRICULAR outward normal as `ht_rad` so coronaries ride 100% flush on systole without bloating!
    def _surface_pt_and_rad(v, th, lift=0.0012):
        cx = -0.004 + 0.026 * (v ** 1.25)
        cy =  0.005 - 0.018 * (v ** 1.15)
        cz =  0.030 - 0.088 * v
        env = math.sin(max(0.02, min(0.98, v)) * math.pi) ** 0.58 * (1.0 - 0.30 * (v ** 1.8))
        rx = 0.043 * env; ry = 0.036 * env
        th_sulc = -0.52 * math.pi + 0.28 * (v - 0.35)
        d_th_a = math.atan2(math.sin(th - th_sulc), math.cos(th - th_sulc))
        sulc_a = math.exp(-0.5 * (d_th_a / 0.16) ** 2) * math.sin(math.pi * v)
        lobe = 1.0 + 0.08 * math.cos(th - 0.25) - 0.095 * sulc_a
        ux, uy = math.cos(th), math.sin(th)
        pt = (cx + (rx * lobe + lift) * ux, cy + (ry * lobe + lift) * uy, cz + 0.004 * math.sin(th) * env)
        rv = Vector((ux, uy, -0.18 * (v - 0.5))).normalized()
        return pt, (rv.x, rv.y, rv.z)

    # Left Anterior Descending (LAD) running sinuous down the anterior interventricular sulcus!
    lad_v = np.linspace(0.14, 0.94, 24)
    lad_pr = [_surface_pt_and_rad(vv, -0.52 * math.pi + 0.28 * (vv - 0.35) + 0.06 * math.sin(vv * 16.0), 0.0012) for vv in lad_v]
    _add_tube_to_bm(bm, [x[0] for x in lad_pr], np.linspace(0.0020, 0.0007, 24), 10, part_id=4.0,
                    s_base=0.22, s_span=0.76, cap_start=True, cap_end=True, attr_buf=ab, rad_override=[x[1] for x in lad_pr])

    # Diagonal & obtuse marginal branches fanning across the thick Left Ventricle
    for v0, v1, dth in ((0.24, 0.68, 0.72), (0.38, 0.80, 0.58), (0.54, 0.88, 0.44)):
        vs = np.linspace(v0, v1, 14)
        dpr = [_surface_pt_and_rad(vv, -0.52 * math.pi + 0.28 * (vv - 0.35) + dth * ((vv - v0) / (v1 - v0)) ** 0.85, 0.0010) for vv in vs]
        _add_tube_to_bm(bm, [x[0] for x in dpr], np.linspace(0.0013, 0.0005, 14), 8, part_id=4.0,
                        s_base=0.20 + 0.80 * v0, s_span=0.80 * (v1 - v0), cap_end=True, attr_buf=ab, rad_override=[x[1] for x in dpr])

    # Right Coronary Artery (RCA) curving around the anterior-right AV groove + marginal branch
    rca_v = np.linspace(0.16, 0.68, 18)
    rpr = [_surface_pt_and_rad(vv, -0.78 * math.pi - 0.42 * (vv - 0.16) + 0.05 * math.sin(vv * 14.0), 0.0011) for vv in rca_v]
    _add_tube_to_bm(bm, [x[0] for x in rpr], np.linspace(0.0016, 0.0006, 18), 8, part_id=4.0,
                    s_base=0.22, s_span=0.55, cap_start=True, cap_end=True, attr_buf=ab, rad_override=[x[1] for x in rpr])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name + '_Mesh')
    bm.to_mesh(me); bm.free()

    for aname in ('ht_part', 'ht_sulcus', 'ht_s'):
        a = me.attributes.new(aname, 'FLOAT', 'POINT')
        a.data.foreach_set('value', np.array(ab[aname], dtype=np.float32))
    ar = me.attributes.new('ht_rad', 'FLOAT_VECTOR', 'POINT')
    ar.data.foreach_set('vector', np.array(ab['ht_rad'], dtype=np.float32).ravel())

    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    obj = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.location = Vector(location)
    obj.scale = Vector((scale, scale, scale))

    clk = _get_or_create_heart_clock(name + '_Clock') if power_absorbed else None
    mat = _make_myocardium_material(name + '_Mat', conduction_clock=clk)
    obj.data.materials.append(mat)

    # 5. Live Cardiac Cycle Geometry Nodes Modifier:
    #    - Ventricular radial contraction (`VentContract`) + helical myocardial apex twist (`ApexTwistRad`)!
    #    - Atrial contraction (`AtrialContract`)!
    #    - Great-vessel systolic pulse expansion (`VesselPulse`)!
    ng = bpy.data.node_groups.new(name + '_BeatGN', 'GeometryNodeTree')
    N, L = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for sname in ('VentContract', 'ApexTwistRad', 'AtrialContract', 'VesselPulse'):
        ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketFloat').default_value = 0.0

    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs['Geometry'], sp.inputs['Geometry'])
    L(sp.outputs['Geometry'], go.inputs['Geometry'])

    pos = N.new('GeometryNodeInputPosition')
    sep = N.new('ShaderNodeSeparateXYZ'); L(pos.outputs['Position'], sep.inputs['Vector'])

    def _att(aname, dt='FLOAT'):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = dt; n.inputs['Name'].default_value = aname
        return n.outputs['Attribute']
    def _m(op, a, b=None):
        n = N.new('ShaderNodeMath'); n.operation = op
        if isinstance(a, (int, float)): n.inputs[0].default_value = float(a)
        else: L(a, n.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)): n.inputs[1].default_value = float(b)
            else: L(b, n.inputs[1])
        return n.outputs[0]

    a_part = _att('ht_part')
    a_s    = _att('ht_s')
    a_rad  = _att('ht_rad', 'FLOAT_VECTOR')

    # Ventricular mask (`part == 0` OR `part == 4` coronaries riding on ventricles!)
    is_vent = N.new('ShaderNodeMapRange'); is_vent.clamp = True
    is_vent.inputs['From Min'].default_value = 0.20; is_vent.inputs['From Max'].default_value = 0.35
    is_vent.inputs['To Min'].default_value = 0.0; is_vent.inputs['To Max'].default_value = 1.0
    L(a_s, is_vent.inputs['Value'])
    # Exclude great vessels (`part == 2` or `3`) from ventricular contraction
    not_gv = N.new('ShaderNodeMapRange'); not_gv.clamp = True
    not_gv.inputs['From Min'].default_value = 1.5; not_gv.inputs['From Max'].default_value = 2.0
    not_gv.inputs['To Min'].default_value = 1.0; not_gv.inputs['To Max'].default_value = 0.0
    L(a_part, not_gv.inputs['Value'])
    is_cor = N.new('ShaderNodeMapRange'); is_cor.clamp = True
    is_cor.inputs['From Min'].default_value = 3.5; is_cor.inputs['From Max'].default_value = 4.0
    is_cor.inputs['To Min'].default_value = 0.0; is_cor.inputs['To Max'].default_value = 1.0
    L(a_part, is_cor.inputs['Value'])
    vent_w = _m('MULTIPLY', is_vent.outputs['Result'], _m('MAXIMUM', not_gv.outputs['Result'], is_cor.outputs['Result']))

    # Atrial mask (`part == 1`)
    d_atr = _m('ABSOLUTE', _m('SUBTRACT', a_part, 1.0))
    atr_mr = N.new('ShaderNodeMapRange'); atr_mr.clamp = True
    atr_mr.inputs['From Min'].default_value = 0.25; atr_mr.inputs['From Max'].default_value = 0.0
    atr_mr.inputs['To Min'].default_value = 0.0; atr_mr.inputs['To Max'].default_value = 1.0
    L(d_atr, atr_mr.inputs['Value'])

    # Great artery mask (`part == 2`)
    d_art = _m('ABSOLUTE', _m('SUBTRACT', a_part, 2.0))
    art_mr = N.new('ShaderNodeMapRange'); art_mr.clamp = True
    art_mr.inputs['From Min'].default_value = 0.25; art_mr.inputs['From Max'].default_value = 0.0
    art_mr.inputs['To Min'].default_value = 0.0; art_mr.inputs['To Max'].default_value = 1.0
    L(d_art, art_mr.inputs['Value'])

    # Taper ventricular radial squeeze smoothly toward the pointed apex (`a_s -> 1.0`) so the
    # thick mid-myocardium squeezes hard (-7.5mm) while the narrow apex tip never self-intersects!
    ap_tap = N.new('ShaderNodeMapRange'); ap_tap.clamp = True; ap_tap.interpolation_type = 'SMOOTHSTEP'
    ap_tap.inputs['From Min'].default_value = 0.98; ap_tap.inputs['From Max'].default_value = 0.72
    ap_tap.inputs['To Min'].default_value = 0.08; ap_tap.inputs['To Max'].default_value = 1.0
    L(a_s, ap_tap.inputs['Value'])

    # 1. Radial squeeze on ventricles (-0.0072m) + atria (-0.0045m) + outward pulse on aorta/pulmonary (+0.0028m)!
    dr_v = _m('MULTIPLY', _m('MULTIPLY', _m('MULTIPLY', vent_w, ap_tap.outputs['Result']), gi.outputs['VentContract']), -0.0072)
    dr_a = _m('MULTIPLY', _m('MULTIPLY', atr_mr.outputs['Result'], gi.outputs['AtrialContract']), -0.0048)
    dr_g = _m('MULTIPLY', _m('MULTIPLY', art_mr.outputs['Result'], gi.outputs['VesselPulse']), 0.0028)
    dr_tot = _m('ADD', _m('ADD', dr_v, dr_a), dr_g)
    v_rad = N.new('ShaderNodeVectorMath'); v_rad.operation = 'SCALE'
    L(a_rad, v_rad.inputs[0]); L(dr_tot, v_rad.inputs['Scale'])

    # 2. Longitudinal base-to-apex ventricular lift (+Z shortening during systole!)
    dz_v = _m('MULTIPLY', _m('MULTIPLY', _m('MULTIPLY', vent_w, a_s), gi.outputs['VentContract']), 0.0068)

    # 3. Helical myocardial wringing twist around Z proportional to `a_s` (apex twists ~11 deg!)
    tw_ang = _m('MULTIPLY', _m('MULTIPLY', vent_w, a_s), gi.outputs['ApexTwistRad'])
    dx_tw = _m('MULTIPLY', _m('MULTIPLY', sep.outputs['Y'], tw_ang), -1.0)
    dy_tw = _m('MULTIPLY', sep.outputs['X'], tw_ang)
    v_tw = N.new('ShaderNodeCombineXYZ')
    L(dx_tw, v_tw.inputs['X']); L(dy_tw, v_tw.inputs['Y']); L(dz_v, v_tw.inputs['Z'])

    v_tot = N.new('ShaderNodeVectorMath'); v_tot.operation = 'ADD'
    L(v_rad.outputs['Vector'], v_tot.inputs[0]); L(v_tw.outputs['Vector'], v_tot.inputs[1])
    L(v_tot.outputs['Vector'], sp.inputs['Offset'])

    mod = obj.modifiers.new(name + '_BeatMod', 'NODES'); mod.node_group = ng
    sub = obj.modifiers.new(name + '_Subsurf', 'SUBSURF'); sub.levels = 1; sub.render_levels = 2
    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}

    print(f'[gulp_heart] Built 4-chamber anatomical heart `{name}` ({len(me.vertices)} verts, scale={scale})', flush=True)
    return dict(
        organ=obj, mod=mod, socks=socks, clock=clk, material=mat,
    )


# ---------------------------------------------------------------------------
# 3. CARDIAC CYCLE BIOMECHANICAL SOLVER (WIGGERS-INSPIRED, VARIABLE BPM!)
# ---------------------------------------------------------------------------
def cardiac_cycle_state(phase_01, intensity=1.0):
    """Evaluate normalized cardiac cycle phase `u in [0, 1)` returning physiological
    atrial systole, ventricular systole ('LUB'), helical apex twist, great-vessel pulse,
    and Purkinje conduction wave position."""
    u = float(phase_01) % 1.0
    # 1. Atrial kick (u: 0.00 -> 0.16, peaks at 0.08)
    atrial = _gauss(u, 0.08, 0.042)
    # 2. Ventricular systole ('LUB': rapid isovolumetric squeeze u: 0.14 -> 0.44, sharp rise + smooth recoil)
    if u < 0.12:
        vent = 0.0
    elif u < 0.28:
        vent = _sm((u - 0.12) / 0.16)
    elif u < 0.50:
        vent = 1.0 - _sm((u - 0.28) / 0.22)
    else:
        vent = 0.0
    # Subtle secondary diastolic rebound ripple ('DUB' valve closure around u=0.46)
    dub_rip = 0.10 * _gauss(u, 0.46, 0.032)
    vent_tot = max(0.0, (vent + dub_rip) * intensity)
    # 3. Helical apex twist (~11.5 deg = 0.20 rad at peak systole)
    twist_rad = 0.21 * vent * intensity
    # 4. Great-vessel arterial pulse (lags ventricular ejection slightly, peaks u=0.31 + dicrotic notch u=0.49!)
    vessel = (_gauss(u, 0.31, 0.085) + 0.26 * _gauss(u, 0.49, 0.038)) * intensity
    # 5. Bio-electric SA -> AV -> Apex -> Purkinje conduction wave position & flash
    cond_pos = max(0.0, min(1.0, (u - 0.02) / 0.36))
    cond_glow = _gauss(u, 0.20, 0.13) * intensity
    return dict(
        u=u, atrial=atrial * intensity, vent=vent_tot, twist_rad=twist_rad,
        vessel=vessel, cond_pos=cond_pos, cond_glow=cond_glow,
    )


def eval_heartbeat(handle, phase_01, intensity=1.0, conduction_gain=1.6, chest_handle=None):
    """Apply live cardiac cycle deformation to a Gulp Heart handle (and optional chest thump!)."""
    st = cardiac_cycle_state(phase_01, intensity=intensity)
    m, sk = handle['mod'], handle['socks']
    m[sk['VentContract']] = float(st['vent'])
    m[sk['ApexTwistRad']] = float(st['twist_rad'])
    m[sk['AtrialContract']] = float(st['atrial'])
    m[sk['VesselPulse']] = float(st['vessel'])
    handle['organ'].update_tag()

    clk = handle.get('clock')
    if clk is not None:
        v_p = clk.nodes.get('CondPos_Val')
        v_g = clk.nodes.get('CondGlow_Val')
        if v_p: v_p.outputs[0].default_value = float(st['cond_pos'])
        if v_g: v_g.outputs[0].default_value = float(st['cond_glow'] * conduction_gain)

    if chest_handle is not None:
        cm, csk = chest_handle['mod'], chest_handle['socks']
        # Crisp left-precordial thump right on ventricular ejection!
        cm[csk['ThumpAmp']] = float(chest_handle['peak_m'] * (st['vent'] ** 1.3))
        chest_handle['body'].update_tag()

    return st


def couple_chest_thump(body_mesh, heart_world_pos, peak_m=0.0009, radius_m=0.026,
                       subxiphoid_z=None, rig=None, name='GULP_Heart_ChestThump'):
    """Couple a very subtle, realistic subxiphoid / epigastric heartbeat elevation right under the
    base of the sternum (xiphoid process). Built in `body_mesh` LOCAL REST SPACE and placed BEFORE
    the Armature modifier so it works at ANY location, rotation, scale, or pose!"""
    rig = GC.find_rig(body_mesh, rig)
    r2b = GC.rig_to_body_rest_matrix(body_mesh, rig)
    # Map world-space `heart_world_pos` back into `body_mesh` local rest space through the live chest bone!
    if rig is not None:
        m_ch = GC.posed_bone_frame_world(rig, ('chest-1', 'chest', 'spine4(drv)', 'spine', 'hip'))
        hc = r2b @ (m_ch.inverted() @ Vector(heart_world_pos))
    else:
        hc = body_mesh.matrix_world.inverted() @ Vector(heart_world_pos)

    vg = body_mesh.vertex_groups.get('GULP_ChestThumpMask')
    if vg is not None:
        body_mesh.vertex_groups.remove(vg)
    vg = body_mesh.vertex_groups.new(name='GULP_ChestThumpMask')

    ctr_x = float(hc.x)
    ctr_z = float(subxiphoid_z) if subxiphoid_z is not None else float(hc.z)
    rx = float(radius_m) * 1.05
    rz = float(radius_m) * 0.85
    cnt = 0
    for v in body_mesh.data.vertices:
        p = v.co
        if p.y > hc.y + 0.02:
            continue
        bony_gate = 1.0 - _sm((p.z - (ctr_z + rz * 0.45)) / max(rz * 0.70, 0.008))
        if bony_gate < 0.01:
            continue
        dx = p.x - ctr_x
        dz = p.z - ctr_z
        if abs(dx) > rx * 2.1 or abs(dz) > rz * 2.3:
            continue
        w = bony_gate * math.exp(-0.5 * ((dx / rx) ** 2 + (dz / rz) ** 2))
        if w > 0.01:
            vg.add([v.index], float(w), 'REPLACE')
            cnt += 1

    for m in list(body_mesh.modifiers):
        if m.name == name:
            body_mesh.modifiers.remove(m)
    ng_name = f'{name}_GN_{body_mesh.name}'
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        ng.nodes.clear(); ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(ng_name, 'GeometryNodeTree')
    N, L = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('ThumpAmp', in_out='INPUT', socket_type='NodeSocketFloat').default_value = 0.0
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    att = N.new('GeometryNodeInputNamedAttribute'); att.data_type = 'FLOAT'; att.inputs['Name'].default_value = 'GULP_ChestThumpMask'
    nrm = N.new('GeometryNodeInputNormal')
    sc_m = N.new('ShaderNodeMath'); sc_m.operation = 'MULTIPLY'
    L(att.outputs['Attribute'], sc_m.inputs[0]); L(gi.outputs['ThumpAmp'], sc_m.inputs[1])
    vsc = N.new('ShaderNodeVectorMath'); vsc.operation = 'SCALE'
    L(nrm.outputs['Normal'], vsc.inputs[0]); L(sc_m.outputs[0], vsc.inputs['Scale'])
    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs['Geometry'], sp.inputs['Geometry']); L(vsc.outputs['Vector'], sp.inputs['Offset']); L(sp.outputs['Geometry'], go.inputs['Geometry'])
    mod = body_mesh.modifiers.new(name, 'NODES'); mod.node_group = ng
    GC.move_before_armature(body_mesh, [name])
    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}
    print(f'[gulp_heart] Coupled rest-space subxiphoid impulse on {body_mesh.name}: {cnt} verts (peak={peak_m*1000:.2f}mm, z={ctr_z:.3f})', flush=True)
    GC.require_mask(cnt, 'couple_chest_thump', body_mesh.name)
    return dict(body=body_mesh, mod=mod, socks=socks, peak_m=float(peak_m))


# ---------------------------------------------------------------------------
# 4. INTEGRATED PHASE ACCUMULATOR & REAL-SOUNDING LUB-DUB WAV SYNTHESIZER
# ---------------------------------------------------------------------------
def integrate_bpm_phases(bpm_fn, duration_s, fps=30.0):
    """Integrate any time-varying `bpm_fn(t_s)` cleanly into per-frame continuous beat phases
    so resting -> racing transitions never jump or glitch!"""
    n_f = max(1, int(round(duration_s * fps)))
    dt = 1.0 / float(fps)
    phases = np.zeros(n_f, dtype=np.float64)
    ph = 0.0
    for i in range(n_f):
        phases[i] = ph
        ph += (float(bpm_fn(i * dt)) / 60.0) * dt
    return phases


def synthesize_heartbeat_wav(wav_path, bpm_fn, duration_s, sr=48000):
    """Synthesize deep, warm, medically authentic S1 ('LUB') + S2 ('DUB') heartbeat stereo audio
    locked to the exact millisecond of `bpm_fn(t_s)`!"""
    n_s = int(round(duration_s * sr))
    dt = 1.0 / float(sr)
    t_arr = np.arange(n_s, dtype=np.float64) * dt
    bpms = np.array([float(bpm_fn(t)) for t in t_arr], dtype=np.float64)
    phase = np.cumsum((bpms / 60.0) * dt)
    u = phase % 1.0

    # Detect beat triggers (phase wrapping across 0.14 = S1 LUB, and 0.44 = S2 DUB!)
    sig = np.zeros(n_s, dtype=np.float64)
    s1_idx = np.where((u[:-1] < 0.14) & (u[1:] >= 0.14))[0]
    s2_idx = np.where((u[:-1] < 0.44) & (u[1:] >= 0.44))[0]

    def _add_thump(idx, f0, f1, dur_s, amp):
        m = min(int(round(dur_s * sr)), n_s - idx)
        if m <= 4:
            return
        lt = np.arange(m, dtype=np.float64) * dt
        # Warm damped muscular valve thump (frequency glides slightly downward like real chest auscultation)
        freq = f0 + (f1 - f0) * (lt / dur_s)
        ph_w = 2.0 * np.pi * np.cumsum(freq) * dt
        env = np.sin(np.pi * np.minimum(1.0, lt / 0.016) * 0.5) * np.exp(-lt / (dur_s * 0.28))
        wave_s = (0.72 * np.sin(ph_w) + 0.28 * np.sin(1.5 * ph_w)) * env * amp
        sig[idx:idx + m] += wave_s

    for ix in s1_idx:
        # S1 'LUB': deeper, fuller, slightly louder as BPM rises!
        gain = 0.65 + 0.30 * min(1.0, max(0.0, (bpms[ix] - 60.0) / 80.0))
        _add_thump(ix, 52.0, 34.0, 0.16, gain)
    for ix in s2_idx:
        # S2 'DUB': slightly higher, snappier semilunar valve snap
        gain = 0.46 + 0.22 * min(1.0, max(0.0, (bpms[ix] - 60.0) / 80.0))
        _add_thump(ix, 72.0, 48.0, 0.11, gain)

    # Subtle warm blood-flow whoosh modulated by systolic ejection
    rng = np.random.default_rng(108)
    whoosh = np.convolve(rng.normal(0.0, 1.0, n_s), np.ones(140) / 140.0, mode='same')
    sys_env = np.exp(-0.5 * ((u - 0.28) / 0.09) ** 2)
    sig += whoosh * sys_env * 0.14

    sig = np.tanh(sig * 1.15) / np.tanh(1.15) * 0.88
    stereo = np.stack([sig, np.roll(sig, 16)], axis=1)
    pcm16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(wav_path, 'wb') as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    print(f'[gulp_heart] Synthesized lub-dub audio -> {wav_path} ({len(s1_idx)} beats)', flush=True)
    return wav_path
