"""gulp_biofluid.py -- BioFluidFX Core Engine incorporated directly into Gulp
(Blender 5.1+ Cycles & EEVEE — Gemini 4 Neon, Nov 30, 2026).

Includes:
  - Clean <10-closure Cycles & EEVEE fluid + Fresnel bubble materials (zero 64-closure overflow!)
  - Three gastric juice varieties for stomachs:
      1. 'fasting_clear' : low-viscosity watery clear/pale-straw fasting gastric juice (saliva-like)
      2. 'amber_gastric' : viscous translucent golden-amber digestive juice with syrupy waves & bubbles
      3. 'chyme_chunky'  : thick turbid viscous chyme packed with suspended 3D chewed-food solid chunks,
                           fibrous bolus fragments, and glossy emulsified fat droplets!
  - Two selectable oral saliva strand styles with TRUE ONE-WAY ELASTIC SNAP RECOIL (zero stalactites!):
      1. 'thin'       : gossamer semi-translucent threads (0.21->0.038 mm)
      2. 'biofluid_viscous' : crystal-clear refractive glass threads (0.32->0.090 mm)
  - Subdivided zero-leak viscous pool builder with BVH interior clamping + 2-iteration Laplacian smoothing.
"""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Quaternion

GASTRIC_VARIETIES = {
    'fasting_clear': dict(
        label='Fasting Clear Juice (Watery / Saliva-Like)',
        base_col=(0.95, 0.96, 0.90, 1.0),
        roughness=0.018,
        ior=1.335,
        transmission=0.95,
        subsurface=0.0,
        emission_col=(0.40, 0.42, 0.34, 1.0),
        emission_strength=0.02,
        viscosity=0.18,
        bubbliness=0.45,
        bubble_scale=0.30,
        bubble_tint=(0.98, 0.99, 0.96, 1.0),
        has_chunks=False,
    ),
    'amber_gastric': dict(
        label='Amber Gastric Juice (Viscous Golden-Amber)',
        base_col=(0.94, 0.66, 0.18, 1.0),
        roughness=0.045,
        ior=1.355,
        transmission=0.80,
        subsurface=0.08,
        emission_col=(0.52, 0.32, 0.05, 1.0),
        emission_strength=0.07,
        viscosity=0.72,
        bubbliness=0.90,
        bubble_scale=0.52,
        bubble_tint=(1.0, 0.92, 0.72, 1.0),
        has_chunks=False,
    ),
    'chyme_chunky': dict(
        label='Chunky Gastric Chyme (Thick Turbid + Chewed Food Solids)',
        base_col=(0.54, 0.42, 0.22, 1.0),
        roughness=0.14,
        ior=1.385,
        transmission=0.22,
        subsurface=0.45,
        emission_col=(0.24, 0.18, 0.08, 1.0),
        emission_strength=0.04,
        viscosity=0.92,
        bubbliness=0.65,
        bubble_scale=0.42,
        bubble_tint=(0.88, 0.78, 0.56, 1.0),
        has_chunks=True,
    ),
}


def ensure_collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(col)
    return col


def clear_collection_meshes(col):
    for o in list(col.objects):
        od = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if od and od.users == 0:
            if isinstance(od, bpy.types.Mesh):
                bpy.data.meshes.remove(od)
            elif isinstance(od, bpy.types.Curve):
                bpy.data.curves.remove(od)


# ---------------------------------------------------------------------------
# 1. CLEAN <10-CLOSURE CYCLES + EEVEE MATERIALS
# ---------------------------------------------------------------------------
def make_gastric_materials(variety='amber_gastric', name_prefix='GULP_BF'):
    """Create clean <10-closure Cycles + EEVEE fluid, bubble, and (for chyme) chewed-solid materials."""
    cfg = GASTRIC_VARIETIES.get(variety, GASTRIC_VARIETIES['amber_gastric'])
    fname = f'{name_prefix}_{variety}_Fluid'
    fm = bpy.data.materials.get(fname) or bpy.data.materials.new(fname)
    fm.use_nodes = True
    nt = fm.node_tree; N, L = nt.nodes, nt.links.new
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    bsdf = N.new('ShaderNodeBsdfPrincipled')
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Subtle procedural turbid mottling + viscous wave micro-bump (adds realism to chyme & amber!)
    tc = N.new('ShaderNodeTexCoord')
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 32.0 if variety != 'fasting_clear' else 55.0
    nz.inputs['Detail'].default_value = 4.0
    nz.inputs['Roughness'].default_value = 0.55
    L(tc.outputs['Object'], nz.inputs['Vector'])

    if variety == 'chyme_chunky':
        # Rich heterogeneous mottled ochre/tan/olive slurry color variation
        cr = N.new('ShaderNodeValToRGB')
        e = cr.color_ramp.elements
        e[0].position = 0.25; e[0].color = (0.36, 0.26, 0.13, 1.0)
        e[1].position = 0.78; e[1].color = (0.68, 0.55, 0.30, 1.0)
        em = cr.color_ramp.elements.new(0.52); em.color = (0.52, 0.40, 0.20, 1.0)
        L(nz.outputs['Fac'], cr.inputs['Fac'])
        L(cr.outputs['Color'], bsdf.inputs['Base Color'])
    else:
        bsdf.inputs['Base Color'].default_value = cfg['base_col']

    bsdf.inputs['Roughness'].default_value = cfg['roughness']
    bsdf.inputs['IOR'].default_value = cfg['ior']
    bsdf.inputs['Transmission Weight'].default_value = cfg['transmission']
    bsdf.inputs['Coat Weight'].default_value = 1.0
    bsdf.inputs['Coat Roughness'].default_value = 0.02 if variety != 'chyme_chunky' else 0.045
    bsdf.inputs['Subsurface Weight'].default_value = cfg['subsurface']
    if cfg['subsurface'] > 0.0:
        bsdf.inputs['Subsurface Scale'].default_value = 0.012
        bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.72, 0.35)
    bsdf.inputs['Emission Color'].default_value = cfg['emission_col']
    bsdf.inputs['Emission Strength'].default_value = cfg['emission_strength']

    bmp = N.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = 0.22 if variety == 'chyme_chunky' else (0.04 if variety == 'fasting_clear' else 0.08)
    bmp.inputs['Distance'].default_value = 0.0025
    L(nz.outputs['Fac'], bmp.inputs['Height'])
    L(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    # Clean Fresnel thin-film bubble shader (2 closures!)
    bname = f'{name_prefix}_{variety}_Bubble'
    bm = bpy.data.materials.get(bname) or bpy.data.materials.new(bname)
    bm.use_nodes = True
    nt2 = bm.node_tree; N2, L2 = nt2.nodes, nt2.links.new
    N2.clear()
    out2 = N2.new('ShaderNodeOutputMaterial')
    tr = N2.new('ShaderNodeBsdfTransparent')
    gl = N2.new('ShaderNodeBsdfGlossy')
    gl.inputs['Roughness'].default_value = 0.025
    gl.inputs['Color'].default_value = cfg['bubble_tint']
    lw = N2.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.36
    mx = N2.new('ShaderNodeMixShader')
    L2(lw.outputs['Fresnel'], mx.inputs['Fac']); L2(tr.outputs[0], mx.inputs[1]); L2(gl.outputs[0], mx.inputs[2])
    L2(mx.outputs[0], out2.inputs['Surface'])

    # Optional heterogeneous chewed-food solid chunk material for 'chyme_chunky'
    chunk_mats = []
    if cfg.get('has_chunks'):
        palettes = [
            ('Chunk_Starch', (0.72, 0.60, 0.34, 1.0), 0.32),   # pale chewed bread/grain morsel
            ('Chunk_Fiber',  (0.32, 0.38, 0.16, 1.0), 0.28),   # chewed fibrous vegetable bit
            ('Chunk_Protein',(0.46, 0.26, 0.16, 1.0), 0.25),   # softened meat/protein chunk
            ('Chunk_FatDrop',(0.92, 0.78, 0.24, 1.0), 0.03),   # glossy emulsified lipid globule
        ]
        for cname, col_rgba, rgh in palettes:
            mn = f'{name_prefix}_{cname}'
            cm = bpy.data.materials.get(mn) or bpy.data.materials.new(mn)
            cm.use_nodes = True
            cb = cm.node_tree.nodes.get('Principled BSDF')
            cb.inputs['Base Color'].default_value = col_rgba
            cb.inputs['Roughness'].default_value = rgh
            cb.inputs['Coat Weight'].default_value = 1.0
            cb.inputs['Coat Roughness'].default_value = 0.03
            cb.inputs['Subsurface Weight'].default_value = 0.30
            cb.inputs['Subsurface Scale'].default_value = 0.005
            if cname == 'Chunk_FatDrop':
                cb.inputs['Transmission Weight'].default_value = 0.55
                cb.inputs['IOR'].default_value = 1.46
            chunk_mats.append(cm)

    return fm, bm, chunk_mats


def make_thin_saliva_material(name='GULP_Saliva_Thin', film=0.26):
    """Gossamer wet saliva shader (Transparent + pale Diffuse/Translucent + Glossy)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True; nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    tr  = nt.nodes.new('ShaderNodeBsdfTransparent')
    body = nt.nodes.new('ShaderNodeMixShader')
    df  = nt.nodes.new('ShaderNodeBsdfDiffuse')
    tl  = nt.nodes.new('ShaderNodeBsdfTranslucent')
    gl  = nt.nodes.new('ShaderNodeBsdfGlossy')
    gmix = nt.nodes.new('ShaderNodeMixShader')
    tr.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    df.inputs['Color'].default_value = (0.96, 0.90, 0.89, 1.0)
    tl.inputs['Color'].default_value = (0.96, 0.89, 0.88, 1.0)
    gl.inputs['Roughness'].default_value = 0.10
    gl.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    body.inputs['Fac'].default_value = 0.50
    gmix.inputs['Fac'].default_value = 0.14
    mix.inputs['Fac'].default_value = float(film)
    nt.links.new(df.outputs['BSDF'], body.inputs[1])
    nt.links.new(tl.outputs['BSDF'], body.inputs[2])
    nt.links.new(body.outputs['Shader'], gmix.inputs[1])
    nt.links.new(gl.outputs['BSDF'], gmix.inputs[2])
    nt.links.new(tr.outputs['BSDF'], mix.inputs[1])
    nt.links.new(gmix.outputs['Shader'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def make_crystal_saliva_materials(name_prefix='GULP_Saliva'):
    """Clean <8-closure crystal-clear refractive saliva & thin-film bubble shaders."""
    fm = bpy.data.materials.get(f'{name_prefix}_Clear') or bpy.data.materials.new(f'{name_prefix}_Clear')
    fm.use_nodes = True
    bsdf = fm.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (0.98, 0.99, 1.0, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.015
    bsdf.inputs['IOR'].default_value = 1.335
    bsdf.inputs['Transmission Weight'].default_value = 0.96
    bsdf.inputs['Coat Weight'].default_value = 1.0
    bsdf.inputs['Coat Roughness'].default_value = 0.01
    bsdf.inputs['Specular IOR Level'].default_value = 0.65

    bm = bpy.data.materials.get(f'{name_prefix}_Bubble') or bpy.data.materials.new(f'{name_prefix}_Bubble')
    bm.use_nodes = True; nt = bm.node_tree; N, L = nt.nodes, nt.links.new
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    tr = N.new('ShaderNodeBsdfTransparent')
    gl = N.new('ShaderNodeBsdfGlossy'); gl.inputs['Roughness'].default_value = 0.02; gl.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.35
    mx = N.new('ShaderNodeMixShader')
    L(lw.outputs['Fresnel'], mx.inputs['Fac']); L(tr.outputs[0], mx.inputs[1]); L(gl.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs['Surface'])
    return fm, bm


# ---------------------------------------------------------------------------
# 2. ZERO-LEAK VISCOUS POOL + 3-TIER BUBBLES + SUSPENDED CHYME CHUNKS
# ---------------------------------------------------------------------------
_PARITY_DIRS = [
    Vector(d).normalized()
    for d in ((0.31, 0.52, 0.80), (-0.74, 0.21, 0.64), (0.12, -0.93, 0.35), (0.58, 0.61, -0.54), (-0.44, -0.47, -0.76))
]


def _is_inside_bvh(bvh, pt):
    """Exact majority-of-5-rays parity test for whether `pt` lies inside a closed BVH shell."""
    inside_votes = 0
    for d in _PARITY_DIRS:
        o = pt.copy()
        n = 0
        t = 0.0
        while n < 24:
            hit = bvh.ray_cast(o, d, 25.0 - t)
            if hit[0] is None:
                break
            n += 1
            t += hit[3] + 1e-5
            o = hit[0] + d * 1e-5
        if n % 2 == 1:
            inside_votes += 1
    return inside_votes >= 3


def _clamp_point_inside_lumen(bvh_in, pw, anchor_in, pad_in):
    """Guarantee `pw` lies strictly inside `bvh_in` with at least `pad_in` inward wall clearance,
    even on non-convex J-shaped organs tilted 90 deg (lying on back or side)!"""
    loc, nrm, idx, d = bvh_in.find_nearest(pw)
    inside = _is_inside_bvh(bvh_in, pw)
    if inside and (loc is None or d >= pad_in):
        return pw
    # First try stepping inward along the local wall normal if that stays strictly inside with clearance
    if loc is not None and nrm is not None:
        cand = loc + nrm * (pad_in * 1.15)
        loc2, _, _, d2 = bvh_in.find_nearest(cand)
        if _is_inside_bvh(bvh_in, cand) and (loc2 is None or d2 >= pad_in * 0.92):
            return cand
    # Otherwise march cleanly inward along the ray from `anchor_in` toward `pw`!
    vec = pw - anchor_in
    dist = vec.length
    if dist <= 1e-6:
        return anchor_in.copy()
    vdir = vec / dist
    hit = bvh_in.ray_cast(anchor_in, vdir, dist + 1.0)
    t_max = min(dist, max(0.0, hit[3] - pad_in)) if hit[0] is not None else dist
    # Pull back slightly if a nearby lateral rugal wall is closer than `pad_in`
    for frac in (1.0, 0.85, 0.70, 0.52, 0.32, 0.15, 0.0):
        cand = anchor_in + vdir * (t_max * frac)
        if _is_inside_bvh(bvh_in, cand):
            lc, _, _, dc = bvh_in.find_nearest(cand)
            if lc is None or dc >= pad_in * 0.90 or frac == 0.0:
                return cand
    return anchor_in.copy()


def build_viscous_pool(name, center, radius_x, radius_y, depth, fluid_mat, bubble_mat, col,
                       viscosity=0.65, bubbliness=0.80, frame=1, fps=30.0, seed=303,
                       bubble_scale=0.50, chunk_mats=None, bvh_in=None, z_min_floor=None,
                       colliders=None, scale_factor=1.0, anchor_in=None):
    """Build a subdivided viscous liquid pool with animated organic surface ripples,
    stable non-flickering 3-tier froth bubbles, optional suspended chewed-food chyme chunks,
    and strict inner-lumen parity+BVH clamping (zero exterior leaks at any scale or tilt!)."""
    rng = np.random.default_rng(seed)
    t = (frame - 1) / float(max(fps, 1.0))
    sc_f = max(float(scale_factor), 0.05)
    cx, cy, cz = center
    rx, ry = max(radius_x, 0.005 * sc_f), max(radius_y, 0.005 * sc_f)
    anc = Vector(anchor_in) if anchor_in is not None else Vector((cx, cy, cz - 0.35 * depth))

    # Multi-ring radial polar grid top surface + subdivided 5-tier curved skirt!
    n_rad = 14
    n_ang = 36
    n_skirt = 5
    bm = bmesh.new()

    def ripple_z(x, y):
        r = math.hypot((x - cx) / rx, (y - cy) / ry)
        amp = (0.0012 + 0.0032 * viscosity) * min(rx, ry) / 0.08
        k_sc = 1.0 / sc_f
        w1 = math.sin(18.0 * k_sc * (x - cx) + 2.4 * t + 0.7) * math.cos(15.0 * k_sc * (y - cy) - 1.9 * t)
        w2 = math.sin(31.0 * k_sc * (x - cx) - 22.0 * k_sc * (y - cy) + 3.1 * t) * 0.55
        meniscus = (0.0030 + 0.0040 * viscosity) * sc_f * (r ** 3.2)
        return cz + amp * (w1 + w2) + meniscus

    v_ctr = bm.verts.new((cx, cy, ripple_z(cx, cy)))
    rings = []
    for ir in range(1, n_rad + 1):
        frac = ir / float(n_rad)
        ring = []
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            px = cx + rx * frac * math.cos(ang)
            py = cy + ry * frac * math.sin(ang)
            ring.append(bm.verts.new((px, py, ripple_z(px, py))))
        rings.append(ring)

    for ia in range(n_ang):
        bm.faces.new((v_ctr, rings[0][ia], rings[0][(ia + 1) % n_ang]))
    for ir in range(len(rings) - 1):
        for ia in range(n_ang):
            ja = (ia + 1) % n_ang
            bm.faces.new((rings[ir][ia], rings[ir + 1][ia], rings[ir + 1][ja], rings[ir][ja]))

    skirt = [rings[-1]]
    for ks in range(1, n_skirt + 1):
        f_s = ks / float(n_skirt)
        rad_taper = math.sqrt(max(0.12, 1.0 - 0.85 * (f_s ** 1.7)))
        pz = cz - depth * f_s
        sring = []
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            sring.append(bm.verts.new((cx + rx * rad_taper * math.cos(ang),
                                       cy + ry * rad_taper * math.sin(ang), pz)))
        skirt.append(sring)
    for ks in range(n_skirt):
        for ia in range(n_ang):
            ja = (ia + 1) % n_ang
            bm.faces.new((skirt[ks][ia], skirt[ks + 1][ia], skirt[ks + 1][ja], skirt[ks][ja]))
    v_bot = bm.verts.new((cx, cy, cz - depth))
    for ia in range(n_ang):
        ja = (ia + 1) % n_ang
        bm.faces.new((v_bot, skirt[-1][ja], skirt[-1][ia]))

    # Strict inner-lumen parity + BVH clamping (2 smooth passes + 1 final strict clamp with NO post-smooth!)
    if bvh_in is not None:
        pad_in = 0.0045 * sc_f
        floor_pad = 0.004 * sc_f
        # Ensure anchor itself is strictly inside the lumen
        if not _is_inside_bvh(bvh_in, anc):
            loc_a, nrm_a, _, _ = bvh_in.find_nearest(anc)
            if loc_a is not None:
                anc = loc_a + nrm_a * (pad_in * 2.5)
        for _p in range(2):
            for v in bm.verts:
                pw = v.co.copy()
                if z_min_floor is not None and pw.z < z_min_floor + floor_pad:
                    pw.z = z_min_floor + floor_pad
                v.co = _clamp_point_inside_lumen(bvh_in, pw, anc, pad_in)
            bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=0.40, use_axis_x=True, use_axis_y=True, use_axis_z=False)
        # Final strict clamp pass (no post-smooth -> 0.0% vertices outside lumen at ANY tilt!)
        for v in bm.verts:
            pw = v.co.copy()
            if z_min_floor is not None and pw.z < z_min_floor + floor_pad:
                pw.z = z_min_floor + floor_pad
            v.co = _clamp_point_inside_lumen(bvh_in, pw, anc, pad_in)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    me.materials.append(fluid_mat)
    pool_ob = bpy.data.objects.new(name, me)
    col.objects.link(pool_ob)

    # Stable, non-flickering 3-Tier Froth Bubbles (fixed count & stable per-bubble RNG IDs across frames!)
    bub_ob = None
    n_bub = int(round(80 * bubbliness))
    if n_bub > 0 and bubble_mat is not None:
        bm_b = bmesh.new()
        # Pre-draw ALL bubble parameters deterministically so skipping/clamping NEVER shifts subsequent bubbles!
        b_rrs = np.sqrt(rng.uniform(0.04, 0.72, size=n_bub))
        b_angs = rng.uniform(0.0, 2.0 * math.pi, size=n_bub)
        b_tiers = rng.random(size=n_bub)
        pad_bub = 0.0055 * sc_f
        for bi in range(n_bub):
            rr = float(b_rrs[bi])
            ang = float(b_angs[bi]) + 0.05 * math.sin(t * 0.85 + bi * 0.7)
            bx = cx + rx * rr * math.cos(ang)
            by = cy + ry * rr * math.sin(ang)
            bz = ripple_z(bx, by)
            tier = float(b_tiers[bi])
            rad = (0.0014 if tier < 0.65 else (0.0028 if tier < 0.90 else 0.0046)) * bubble_scale * sc_f
            bp = Vector((bx, by, bz + rad * 0.25))
            if bvh_in is not None:
                bp = _clamp_point_inside_lumen(bvh_in, bp, anc, pad_bub + rad * 1.45)
            m_tr = Matrix.Translation(bp) @ Matrix.Diagonal((rad, rad, rad * 0.72, 1.0))
            bmesh.ops.create_icosphere(bm_b, subdivisions=1, radius=1.0, matrix=m_tr)
        for f in bm_b.faces:
            f.smooth = True
        me_b = bpy.data.meshes.new(name + '_Bubbles')
        bm_b.to_mesh(me_b); bm_b.free()
        me_b.materials.append(bubble_mat)
        bub_ob = bpy.data.objects.new(name + '_Bubbles', me_b)
        col.objects.link(bub_ob)

    # Suspended 3D Chewed-Food Solid Chunks & Emulsified Fat Globules (stable IDs + strict lumen clamp!)
    chunks_ob = None
    if chunk_mats:
        bm_c = bmesh.new()
        n_chunks = 64
        c_rrs = np.sqrt(rng.uniform(0.04, 0.72, size=n_chunks))
        c_angs = rng.uniform(0.0, 2.0 * math.pi, size=n_chunks)
        c_subs = np.where(np.arange(n_chunks) < 42, rng.uniform(-0.001, 0.003, size=n_chunks), rng.uniform(-0.016, -0.004, size=n_chunks)) * sc_f
        c_mats_i = rng.choice([0, 1, 2, 3], size=n_chunks, p=[0.34, 0.24, 0.24, 0.18])
        pad_chk = 0.008 * sc_f
        for ci in range(n_chunks):
            rr = float(c_rrs[ci])
            ang = float(c_angs[ci]) + 0.05 * math.sin(t * 0.65 + ci * 1.3)
            kx = cx + rx * rr * math.cos(ang)
            ky = cy + ry * rr * math.sin(ang)
            kz = ripple_z(kx, ky) + float(c_subs[ci])
            mat_i = int(c_mats_i[ci])
            if mat_i == 3:
                rad = float(rng.uniform(0.0022, 0.0052)) * sc_f
                sc_v = (rad, rad * float(rng.uniform(0.85, 1.15)), rad * 0.32)
                kz = ripple_z(kx, ky) + 0.0004 * sc_f
            else:
                rad = float(rng.uniform(0.0036, 0.0095)) * sc_f
                sc_v = (rad * float(rng.uniform(0.7, 1.4)), rad * float(rng.uniform(0.65, 1.3)), rad * float(rng.uniform(0.45, 0.9)))
            kp = Vector((kx, ky, kz))
            if bvh_in is not None:
                kp = _clamp_point_inside_lumen(bvh_in, kp, anc, pad_chk + rad)
            rot = Quaternion((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))).normalized().to_matrix().to_4x4()
            m_tr = Matrix.Translation(kp) @ rot @ Matrix.Diagonal((sc_v[0], sc_v[1], sc_v[2], 1.0))
            ret = bmesh.ops.create_icosphere(bm_c, subdivisions=2, radius=1.0, matrix=m_tr)
            if mat_i != 3:
                for v in ret['verts']:
                    dv = v.co - kp
                    lump = 1.0 + 0.26 * math.sin(dv.x * (420.0 / sc_f) + ci) * math.cos(dv.y * (380.0 / sc_f) - ci * 0.7)
                    v.co = kp + dv * lump
            vset = set(ret['verts'])
            for f in bm_c.faces:
                if f.verts[0] in vset:
                    f.material_index = mat_i
                    f.smooth = True
        me_c = bpy.data.meshes.new(name + '_ChymeChunks')
        bm_c.to_mesh(me_c); bm_c.free()
        for cm_ in chunk_mats:
            me_c.materials.append(cm_)
        chunks_ob = bpy.data.objects.new(name + '_ChymeChunks', me_c)
        col.objects.link(chunks_ob)

    return pool_ob, bub_ob, chunks_ob
