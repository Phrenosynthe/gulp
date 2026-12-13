"""
gulp_intestine.py -- Coiled Small Intestine, Pyloric Sphincter, Segmentation/Peristalsis
Motility, Traveling Lower-Belly Bulge Coupling, and Multi-Bone Spine Skinning for Gulp!

Completes the full Gulp GI tract pipeline:
  mouth/tongue/velum -> pharynx/epiglottis -> peristaltic esophagus -> double-walled cortical stomach
  -> pyloric sphincter -> coiled small intestine (duodenal C-loop + jejunal/ileal coils)!

Key Features:
  1. `build_coiled_intestine(...)`: Double-walled hydrostatic coiled lumen along a twist-free
     Bishop-framed 3D spline (duodenal C-loop + 4-5 meandering abdominal coils) with circular
     `plicae circulares` (valves of Kerckring), velvety mucosal micro-villi bump + fine vascularization.
  2. `attach_pyloric_and_motility(...)`: Live Geometry Nodes motility stack supporting:
       - `PyloricOpen` (0..1): rhythmic pyloric sphincter opening/closure at s=0..0.06
       - `SegPhase` / `SegAmp`: true alternating segmentation contractions (kneading rings!)
       - `PeriPos` / `PeriAmp`: slow propulsive peristaltic wave + ahead-of-bolus dilation
       - `BolusS` / `BolusStretch`: localized lumen stretch tracking a traveling bolus/object
  3. `eval_centerline(handle, s)`: where to put any bolus/object along
     the coiled 3D centerline in exact world coordinates (even when the character is bent!).
  4. `couple_lower_belly_bulge(...)`: Drives a smooth C2 traveling sub-umbilical bulge on the
     character's external lower abdomen following the bolus across the coils!
  5. `skin_organ_to_spine(organ_obj, rig, ...)`: Automatically paints smooth C2 multi-bone spine
     skinning weights (`head`, `neck`, `chest`, `abdomenUpper`, `abdomenLower`, `pelvis`) so ANY
     Gulp organ (esophagus, stomach, or intestine) bends organically in seated, crunched, arched,
     and all-fours poses without kinking or detaching!
"""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from . import gulp_common as GC


# ---------------------------------------------------------------------------
# 1. MULTI-BONE SPINE SKINNING FOR BENT / NON-STANDING CHARACTER POSTURES
# ---------------------------------------------------------------------------
def _find_spine_chain(rig):
    """Auto-detect an ordered pelvis -> abdomen -> chest -> neck -> head bone chain on Daz G8/G9,
    Rigify, Mixamo, or generic humanoid armatures."""
    bones = rig.data.bones
    # Candidate name groups ordered from bottom (pelvis) to top (head)
    groups = [
        ('pelvis', 'hip', 'hips', 'mixamorig:Hips', 'DEF-pelvis'),
        ('abdomenLower', 'spine', 'spine_01', 'abdomen', 'mixamorig:Spine', 'DEF-spine'),
        ('abdomenUpper', 'spine1', 'spine_02', 'abdomen2', 'mixamorig:Spine1', 'DEF-spine.001'),
        ('chestLower', 'chest', 'spine2', 'spine_03', 'mixamorig:Spine2', 'DEF-spine.002'),
        ('chestUpper', 'chest-1', 'spine3', 'upperchest', 'DEF-spine.003'),
        ('neckLower', 'neck', 'neck_01', 'mixamorig:Neck', 'DEF-spine.004'),
        ('neckUpper', 'neck-1', 'neck_02', 'DEF-spine.005'),
        ('head', 'Head', 'mixamorig:Head', 'DEF-spine.006'),
    ]
    found = []
    seen = set()
    for grp in groups:
        for nm in GC.expand_bone_names(grp):
            b = bones.get(nm)
            if b is not None and b.name not in seen:
                found.append(b)
                seen.add(b.name)
                break
    # Fallback: pick any central bones sorted by head_local.z
    if len(found) < 3:
        cands = [b for b in bones if abs(b.head_local.x) < 0.025 and not b.name.lower().startswith(('l', 'r'))]
        cands.sort(key=lambda b: float(b.head_local.z))
        found = cands[:8]
    return found


def skin_organ_to_spine(organ_obj, rig, bone_names=None, sigma_m=0.075,
                        clear_parent=True, keep_transform=True, name='GULP_SpineArmature'):
    """Smoothly skin any Gulp internal organ (esophagus, stomach, or intestine) across a character's
    multi-bone spine chain so it bends organically in seated, crunched, arched, or all-fours poses!

    Uses smooth Gaussian distance weighting along each bone segment in rest/world space, normalized
    so total weight == 1.0 per vertex (zero drift, zero rigid-pipe detachment!), and places the
    Armature modifier cleanly at index 0 (or right after rest-space geometry build).
    """
    if rig is None or rig.type != 'ARMATURE':
        return None
    if bone_names:
        chain = [rig.data.bones[n] for n in bone_names if n in rig.data.bones]
    else:
        chain = _find_spine_chain(rig)
    if not chain:
        raise ValueError(f'No spine bones found on armature {rig.name}')

    # Preserve current world matrix while re-parenting cleanly to rig root (object parent, NOT rigid bone!)
    mw_orig = organ_obj.matrix_world.copy()
    if clear_parent:
        organ_obj.parent = rig
        organ_obj.parent_type = 'OBJECT'
        if keep_transform:
            organ_obj.matrix_world = mw_orig

    # Compute bone segment midpoints & endpoints in world space (rest pose of rig!)
    mw_r = rig.matrix_world
    segs = []
    for b in chain:
        p0 = np.array(mw_r @ b.head_local, dtype=np.float64)
        p1 = np.array(mw_r @ b.tail_local, dtype=np.float64)
        segs.append((b.name, p0, p1))

    # Create/refresh vertex groups for each spine bone
    vgs = {}
    for bname, _, _ in segs:
        if bname in organ_obj.vertex_groups:
            organ_obj.vertex_groups.remove(organ_obj.vertex_groups[bname])
        vgs[bname] = organ_obj.vertex_groups.new(name=bname)

    inv_2s2 = 1.0 / (2.0 * max(0.015, float(sigma_m)) ** 2)
    mw_o = organ_obj.matrix_world
    for v in organ_obj.data.vertices:
        pw = np.array(mw_o @ v.co, dtype=np.float64)
        ws = []
        for bname, p0, p1 in segs:
            ab = p1 - p0
            l2 = float(np.dot(ab, ab))
            t = 0.0 if l2 < 1e-8 else max(0.0, min(1.0, float(np.dot(pw - p0, ab)) / l2))
            proj = p0 + t * ab
            # Weight primarily by vertical Z proximity + 3D distance so lateral coils share clean spine level!
            dz = pw[2] - proj[2]
            d3 = np.linalg.norm(pw - proj)
            d_eff = 0.72 * abs(dz) + 0.28 * d3
            w = math.exp(-(d_eff * d_eff) * inv_2s2)
            ws.append((bname, w))
        w_sum = sum(w for _, w in ws)
        if w_sum < 1e-12:
            # Fallback to nearest bone
            ws.sort(key=lambda x: x[1], reverse=True)
            vgs[ws[0][0]].add([v.index], 1.0, 'REPLACE')
        else:
            for bname, w in ws:
                wn = w / w_sum
                if wn > 0.005:
                    vgs[bname].add([v.index], float(wn), 'REPLACE')

    # Add or refresh Armature modifier (placed cleanly at top of stack before motility/gyri/subsurf!)
    for m in list(organ_obj.modifiers):
        if m.name == name:
            organ_obj.modifiers.remove(m)
    am = organ_obj.modifiers.new(name, 'ARMATURE')
    am.object = rig
    am.use_deform_preserve_volume = True
    with bpy.context.temp_override(object=organ_obj, active_object=organ_obj):
        bpy.ops.object.modifier_move_to_index(modifier=am.name, index=0)

    print(f'[gulp_intestine] Skinned {organ_obj.name} across {len(segs)} spine bones: {[s[0] for s in segs]}', flush=True)
    return am


# ---------------------------------------------------------------------------
# 2. TWIST-FREE COILED INTESTINE CENTERLINE & DOUBLE-WALLED MESH BUILDER
# ---------------------------------------------------------------------------
def _catmull_rom_sample(ctrl_pts, n_pts=240):
    """Smooth centripetal Catmull-Rom spline sampling through 3D control points `ctrl_pts`."""
    P = np.asarray(ctrl_pts, dtype=np.float64)
    m = len(P)
    # Pad endpoints by reflection for natural C1 end tangents
    P_ext = np.vstack([2.0 * P[0] - P[1], P, 2.0 * P[-1] - P[-2]])
    # Arc-length parameterization across segments
    seg_lens = np.linalg.norm(P[1:] - P[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    tot = max(cum[-1], 1e-8)
    targets = np.linspace(0.0, tot, n_pts)
    out = np.zeros((n_pts, 3), dtype=np.float64)
    for k, d in enumerate(targets):
        idx = int(np.searchsorted(cum, d, side='right')) - 1
        idx = max(0, min(m - 2, idx))
        seg_l = max(cum[idx + 1] - cum[idx], 1e-8)
        t = (d - cum[idx]) / seg_l
        p0, p1, p2, p3 = P_ext[idx], P_ext[idx + 1], P_ext[idx + 2], P_ext[idx + 3]
        t2, t3 = t * t, t * t * t
        out[k] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
    return out


def _separate_nonadjacent_loops(pts, min_sep=0.0355, arc_excl=0.12, n_iters=90):
    """Push any non-adjacent centerline points (arc-length separation > `arc_excl`) apart until
    minimum 3D centre-to-centre distance >= `min_sep` (e.g. > 2 * outer_radius = 32 mm),
    keeping both endpoints (pylorus & ileocecal junction) pinned cleanly!"""
    P = np.array(pts, dtype=np.float64, copy=True)
    n = len(P)
    if n < 8:
        return P
    p_start = P[0].copy()
    p_end = P[-1].copy()
    for it in range(n_iters):
        segs = np.linalg.norm(P[1:] - P[:-1], axis=1)
        arc = np.concatenate([[0.0], np.cumsum(segs)])
        diff = P[:, None, :] - P[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        far_mask = np.abs(arc[:, None] - arc[None, :]) > arc_excl
        close_mask = far_mask & (dist2 < (min_sep * min_sep))
        ii, jj = np.where(np.triu(close_mask, k=1))
        if len(ii) == 0:
            break
        disp = np.zeros_like(P)
        for a, b in zip(ii, jj):
            dvec = P[a] - P[b]
            d = float(np.linalg.norm(dvec))
            if d < 1e-6:
                dvec = np.array([0.0, 1.0 if (a % 2 == 0) else -1.0, 0.25])
                d = float(np.linalg.norm(dvec))
            push = 0.56 * (min_sep - d) * (dvec / d)
            # Favor slightly more anterior/posterior (Y) and vertical (Z) spreading so abdominal width stays tidy
            push[1] *= 1.15
            disp[a] += push
            disp[b] -= push
        # Clamp per-step shift and apply with endpoints pinned
        step_norm = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = np.where(step_norm > 0.008, disp * (0.008 / np.maximum(step_norm, 1e-8)), disp)
        P[1:-1] += disp[1:-1]
        # Mild Laplacian smoothing only in early/mid iterations so curves stay lush and tangent-smooth
        if it < n_iters - 15:
            sm = 0.5 * (P[:-2] + P[2:]) - P[1:-1]
            P[1:-1] += 0.14 * sm
        P[0] = p_start
        P[-1] = p_end
    return P


def _generate_coiled_spline(start_pt, width_x=0.145, depth_y=0.055, height_z=0.155,
                            n_coils=4.5, n_pts=240, anatomical=True, min_loop_sep=0.0355):
    """Generate a smooth, self-intersection-free 3D small intestine centerline starting at
    `start_pt` (distal pylorus).

    When `anatomical=True` (default), traces a realistic C-shaped duodenum leaving the pylorus,
    packed asymmetric jejunum/ileum loops tucked inside the central-lower abdomen, and terminates
    cleanly at the **ileocecal junction** in the lower-right quadrant (`-X` anatomical right)!"""
    p0 = np.array(start_pt, dtype=np.float64)
    if not anatomical:
        pts = np.zeros((n_pts, 3), dtype=np.float64)
        for i in range(n_pts):
            s = i / float(n_pts - 1)
            ramp = min(1.0, s / 0.14); ramp = ramp * ramp * (3.0 - 2.0 * ramp)
            taper_bot = 1.0 - 0.28 * (s ** 1.6)
            phase = 2.0 * math.pi * n_coils * s
            x_off = 0.5 * width_x * taper_bot * ramp * math.sin(phase) + 0.014 * math.sin(2.0 * phase) * ramp
            y_off = -0.5 * depth_y * (0.35 + 0.65 * math.cos(phase * 0.5)) * ramp - 0.012 * math.sin(phase * 1.5) * ramp
            z_off = -height_z * (s ** 0.96) + 0.009 * math.sin(phase) * ramp * (1.0 - s)
            pts[i] = p0 + np.array([x_off, y_off, z_off])
        return _separate_nonadjacent_loops(pts, min_sep=min_loop_sep) if min_loop_sep > 0 else pts

    # Anatomical small intestine (character faces -Y, +Z up => -X = anatomical RIGHT, +X = anatomical LEFT):
    #   1. Duodenal C-loop sweeping right (-X) & slightly back (+Y), then crossing midline to upper-left (+X)
    #   2. Organic asymmetric jejunum (upper-left to central) & ileum (central to lower-pelvic) loops
    #      staggered cleanly across anterior/posterior mesenteric depth planes so loops NEVER intersect!
    #   3. Terminal ileum sweeping cleanly into lower-right quadrant (-X) to meet the cecum at ileocecal valve!
    wx = float(width_x) * 0.5
    dy = max(float(depth_y), 0.056)
    hz = float(height_z)
    cx_mid = -p0[0]  # relative shift to abdominal midline x=0
    ctrl = [
        # Pylorus -> Duodenal C-loop (curves anatomical right -X, posterior +Y, then across behind to left +X)
        (0.00,             0.000,       0.000),
        (cx_mid - 0.44*wx,  0.34*dy, -0.04*hz),
        (cx_mid - 0.58*wx,  0.54*dy, -0.17*hz),
        (cx_mid - 0.10*wx,  0.48*dy, -0.24*hz),
        (cx_mid + 0.46*wx,  0.18*dy, -0.20*hz),  # duodenojejunal flexure (upper-left)
        # Upper jejunal organic loops (staggered anterior -Y vs mid-plane)
        (cx_mid + 0.80*wx, -0.42*dy, -0.28*hz),
        (cx_mid + 0.16*wx, -0.70*dy, -0.35*hz),
        (cx_mid - 0.58*wx, -0.52*dy, -0.33*hz),
        (cx_mid - 0.76*wx,  0.10*dy, -0.46*hz),
        # Mid jejunum/ileum packed meandering folds (clean vertical & depth clearance)
        (cx_mid - 0.08*wx,  0.22*dy, -0.52*hz),
        (cx_mid + 0.72*wx,  0.04*dy, -0.50*hz),
        (cx_mid + 0.76*wx, -0.56*dy, -0.62*hz),
        (cx_mid + 0.06*wx, -0.72*dy, -0.66*hz),
        (cx_mid - 0.68*wx, -0.54*dy, -0.64*hz),
        (cx_mid - 0.60*wx,  0.14*dy, -0.78*hz),
        # Lower pelvic ileal loops sweeping cleanly toward the lower-right ileocecal junction!
        (cx_mid + 0.18*wx,  0.12*dy, -0.84*hz),
        (cx_mid + 0.60*wx, -0.46*dy, -0.88*hz),
        (cx_mid + 0.12*wx, -0.58*dy, -1.00*hz),
        (cx_mid - 0.36*wx, -0.44*dy, -0.96*hz),
        (cx_mid - 0.78*wx, -0.14*dy, -0.88*hz),  # Terminal ileum arriving cleanly at right-lower ileocecal valve!
    ]
    pts_rel = _catmull_rom_sample(ctrl, n_pts=n_pts)
    pts = pts_rel + p0[None, :]
    if min_loop_sep > 0:
        pts = _separate_nonadjacent_loops(pts, min_sep=min_loop_sep)
    return pts


def _bishop_frames(pts):
    """Compute twist-free parallel-transport (Bishop) frames (T, N, B) along 3D polyline `pts`."""
    n = len(pts)
    T = np.zeros_like(pts)
    for i in range(n):
        d = pts[min(n - 1, i + 1)] - pts[max(0, i - 1)]
        T[i] = d / max(np.linalg.norm(d), 1e-8)

    N = np.zeros_like(pts)
    B = np.zeros_like(pts)
    # Initial normal perpendicular to T[0]
    ref = np.array([0.0, -1.0, 0.0]) if abs(T[0, 1]) < 0.85 else np.array([1.0, 0.0, 0.0])
    n0 = ref - np.dot(ref, T[0]) * T[0]
    N[0] = n0 / max(np.linalg.norm(n0), 1e-8)
    B[0] = np.cross(T[0], N[0])

    for i in range(1, n):
        v = np.cross(T[i - 1], T[i])
        sn = float(np.linalg.norm(v))
        cs = float(np.clip(np.dot(T[i - 1], T[i]), -1.0, 1.0))
        if sn < 1e-8:
            N[i] = N[i - 1]
        else:
            axis = v / sn
            ang = math.atan2(sn, cs)
            # Rodrigues rotation of N[i-1] around axis by ang
            n_prev = N[i - 1]
            N[i] = (n_prev * math.cos(ang)
                    + np.cross(axis, n_prev) * math.sin(ang)
                    + axis * np.dot(axis, n_prev) * (1.0 - math.cos(ang)))
        N[i] = N[i] - np.dot(N[i], T[i]) * T[i]
        N[i] /= max(np.linalg.norm(N[i]), 1e-8)
        B[i] = np.cross(T[i], N[i])
    return T, N, B


def _get_or_create_surge_clock(name='GULP_Absorption_Surge_Clock'):
    """Shared shader clock node group driving the red bio-electric absorption surge across
    small-intestine mucosa crackles, mesenteric energy filaments, and external skin glow."""
    return GC.value_clock(name, [(s, s + '_Val', d) for s, d in (('SurgeS', -0.2), ('SurgeIntensity', 0.0), ('SurgePhase', 0.0),
                                                               ('SurgeClimbZ', 0.98), ('SolidFac', 0.0))])


def make_intestine_mucosa_material(name='GULP_Intestine_Mucosa', power_absorbed=False):
    """Velvety coral-pink vascularized small-intestine mucosa & serosa shader with micro-villi
    tactile texture, moist biological gloss, and optional red bio-electric absorption surge arcs!"""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    Nn, Ln = nt.nodes, nt.links.new
    Nn.clear()

    out = Nn.new('ShaderNodeOutputMaterial')
    bsdf = Nn.new('ShaderNodeBsdfPrincipled')
    Ln(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tc = Nn.new('ShaderNodeTexCoord')
    att_in = Nn.new('ShaderNodeAttribute'); att_in.attribute_name = 'int_is_inner'
    att_s = Nn.new('ShaderNodeAttribute'); att_s.attribute_name = 'int_s'

    nz_villi = Nn.new('ShaderNodeTexNoise')
    nz_villi.inputs['Scale'].default_value = 185.0
    nz_villi.inputs['Detail'].default_value = 6.0
    nz_villi.inputs['Roughness'].default_value = 0.65
    Ln(tc.outputs['Object'], nz_villi.inputs['Vector'])

    nz_vein = Nn.new('ShaderNodeTexVoronoi')
    nz_vein.feature = 'DISTANCE_TO_EDGE'
    nz_vein.inputs['Scale'].default_value = 46.0
    Ln(tc.outputs['Object'], nz_vein.inputs['Vector'])

    vein_ramp = Nn.new('ShaderNodeMapRange')
    vein_ramp.inputs['From Min'].default_value = 0.0; vein_ramp.inputs['From Max'].default_value = 0.065
    vein_ramp.inputs['To Min'].default_value = 1.0; vein_ramp.inputs['To Max'].default_value = 0.0
    Ln(nz_vein.outputs['Distance'], vein_ramp.inputs['Value'])

    c_inner = Nn.new('ShaderNodeMix'); c_inner.data_type = 'RGBA'
    c_inner.inputs['A'].default_value = (0.28, 0.048, 0.052, 1.0)
    c_inner.inputs['B'].default_value = (0.46, 0.105, 0.100, 1.0)
    Ln(nz_villi.outputs['Fac'], c_inner.inputs['Factor'])

    c_outer = Nn.new('ShaderNodeMix'); c_outer.data_type = 'RGBA'
    c_outer.inputs['A'].default_value = (0.48, 0.16, 0.15, 1.0)
    c_outer.inputs['B'].default_value = (0.64, 0.24, 0.21, 1.0)
    Ln(nz_villi.outputs['Fac'], c_outer.inputs['Factor'])

    c_wall = Nn.new('ShaderNodeMix'); c_wall.data_type = 'RGBA'
    Ln(att_in.outputs['Fac'], c_wall.inputs['Factor'])
    Ln(c_outer.outputs['Result'], c_wall.inputs['A'])
    Ln(c_inner.outputs['Result'], c_wall.inputs['B'])

    c_fin = Nn.new('ShaderNodeMix'); c_fin.data_type = 'RGBA'
    c_fin.inputs['B'].default_value = (0.24, 0.03, 0.04, 1.0)
    v_sc = Nn.new('ShaderNodeMath'); v_sc.operation = 'MULTIPLY'
    Ln(vein_ramp.outputs['Result'], v_sc.inputs[0]); v_sc.inputs[1].default_value = 0.52
    Ln(v_sc.outputs['Value'], c_fin.inputs['Factor'])
    Ln(c_wall.outputs['Result'], c_fin.inputs['A'])
    Ln(c_fin.outputs['Result'], bsdf.inputs['Base Color'])

    bsdf.inputs['Roughness'].default_value = 0.22
    bsdf.inputs['Specular IOR Level'].default_value = 0.45
    bsdf.inputs['Coat Weight'].default_value = 0.48
    bsdf.inputs['Coat Roughness'].default_value = 0.14
    bsdf.inputs['Subsurface Weight'].default_value = 0.18
    bsdf.inputs['Subsurface Scale'].default_value = 0.006
    bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.28, 0.22)

    if power_absorbed:
        # Contraction-synced crimson bio-electric capillary crackles firing around active absorption site `SurgeS`!
        clk = Nn.new('ShaderNodeGroup')
        clk.node_tree = bpy.data.node_groups.get('GULP_Absorption_Surge_Clock') or _get_or_create_surge_clock()

        ds = Nn.new('ShaderNodeMath'); ds.operation = 'SUBTRACT'
        Ln(att_s.outputs['Fac'], ds.inputs[0]); Ln(clk.outputs['SurgeS'], ds.inputs[1])
        ds_n = Nn.new('ShaderNodeMath'); ds_n.operation = 'DIVIDE'
        Ln(ds.outputs['Value'], ds_n.inputs[0]); ds_n.inputs[1].default_value = 0.11
        ds_sq = Nn.new('ShaderNodeMath'); ds_sq.operation = 'POWER'
        Ln(ds_n.outputs['Value'], ds_sq.inputs[0]); ds_sq.inputs[1].default_value = 2.0
        g_arg = Nn.new('ShaderNodeMath'); g_arg.operation = 'MULTIPLY'
        g_arg.inputs[0].default_value = -0.5; Ln(ds_sq.outputs['Value'], g_arg.inputs[1])
        g_env = Nn.new('ShaderNodeMath'); g_env.operation = 'EXPONENT'
        Ln(g_arg.outputs['Value'], g_env.inputs[0])

        # Sharp flickering electric micro-arcs along capillary Voronoi edges + 4D spark noise
        nz_arc = Nn.new('ShaderNodeTexNoise'); nz_arc.noise_dimensions = '4D'
        nz_arc.inputs['Scale'].default_value = 54.0; nz_arc.inputs['Detail'].default_value = 5.0
        Ln(tc.outputs['Object'], nz_arc.inputs['Vector']); Ln(clk.outputs['SurgePhase'], nz_arc.inputs['W'])
        arc_sharp = Nn.new('ShaderNodeMapRange')
        arc_sharp.inputs['From Min'].default_value = 0.44; arc_sharp.inputs['From Max'].default_value = 0.68
        arc_sharp.inputs['To Min'].default_value = 0.0; arc_sharp.inputs['To Max'].default_value = 1.0
        Ln(nz_arc.outputs['Fac'], arc_sharp.inputs['Value'])

        # Combine hot electric vein web (sharp bright filaments) + softer crimson tissue glow
        v_arc = Nn.new('ShaderNodeMath'); v_arc.operation = 'MULTIPLY'
        Ln(vein_ramp.outputs['Result'], v_arc.inputs[0]); Ln(arc_sharp.outputs['Result'], v_arc.inputs[1])
        glow_mix = Nn.new('ShaderNodeMath'); glow_mix.operation = 'MULTIPLY_ADD'
        Ln(v_arc.outputs['Value'], glow_mix.inputs[0]); glow_mix.inputs[1].default_value = 8.5; glow_mix.inputs[2].default_value = 0.35
        e1 = Nn.new('ShaderNodeMath'); e1.operation = 'MULTIPLY'
        Ln(glow_mix.outputs['Value'], e1.inputs[0]); Ln(g_env.outputs['Value'], e1.inputs[1])
        e_fin = Nn.new('ShaderNodeMath'); e_fin.operation = 'MULTIPLY'
        Ln(e1.outputs['Value'], e_fin.inputs[0]); Ln(clk.outputs['SurgeIntensity'], e_fin.inputs[1])

        # Deep saturated electric crimson (stays vivid ruby-red under AgX!)
        ec_mix = Nn.new('ShaderNodeMix'); ec_mix.data_type = 'RGBA'
        ec_mix.inputs['A'].default_value = (0.95, 0.008, 0.015, 1.0)
        ec_mix.inputs['B'].default_value = (1.00, 0.04, 0.05, 1.0)
        Ln(v_arc.outputs['Value'], ec_mix.inputs['Factor'])
        Ln(ec_mix.outputs['Result'], bsdf.inputs['Emission Color'])
        e_boost = Nn.new('ShaderNodeMath'); e_boost.operation = 'MULTIPLY'
        Ln(e_fin.outputs['Value'], e_boost.inputs[0]); e_boost.inputs[1].default_value = 2.4
        Ln(e_boost.outputs['Value'], bsdf.inputs['Emission Strength'])

    bmp = Nn.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = 0.28
    bmp.inputs['Distance'].default_value = 0.0012
    Ln(nz_villi.outputs['Fac'], bmp.inputs['Height'])
    Ln(bmp.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def build_coiled_intestine(start_pt=(0.025, -0.020, 1.065), width_x=0.145, depth_y=0.052,
                           height_z=0.145, n_coils=4.5, lumen_radius=0.014, wall_thickness=0.0032,
                           n_rings=220, n_seg=28, anatomical=True, power_absorbed=False,
                           name='GULP_Coiled_Intestine', collection=None):
    """Build a double-walled hydrostatic coiled small intestine mesh (pyloric sphincter ->
    duodenal C-loop -> organic jejunal/ileal coils -> lower-right ileocecal valve) with
    parametric attributes for plicae circulares, segmentation, peristalsis, and red absorption surge!"""
    pts = _generate_coiled_spline(start_pt, width_x=width_x, depth_y=depth_y,
                                  height_z=height_z, n_coils=n_coils, n_pts=n_rings,
                                  anatomical=anatomical)
    T, N, B = _bishop_frames(pts)

    bm = bmesh.new()
    # Store per-vertex parametric data before converting to mesh
    v_s, v_th, v_rad, v_r0, v_in = [], [], [], [], []

    def _add_tube(is_inner):
        ring_verts = []
        for i in range(n_rings):
            s = i / float(n_rings - 1)
            # Subtle tapering from duodenum (~1.12x) -> ileum (~0.82x) + gentle pyloric neck taper at s<0.05!
            pyl = 0.78 + 0.22 * min(1.0, s / 0.06)
            r_loc = lumen_radius * pyl * (1.12 - 0.30 * s)
            r_use = r_loc if is_inner else (r_loc + wall_thickness)
            ring = []
            for j in range(n_seg):
                th = 2.0 * math.pi * j / float(n_seg)
                rad = math.cos(th) * N[i] + math.sin(th) * B[i]
                co = pts[i] + r_use * rad
                v = bm.verts.new(Vector(co))
                ring.append(v)
                v_s.append(s)
                v_th.append(th)
                v_rad.append(tuple(rad))
                v_r0.append(r_loc)
                v_in.append(1.0 if is_inner else 0.0)
            ring_verts.append(ring)
        for i in range(n_rings - 1):
            r0, r1 = ring_verts[i], ring_verts[i + 1]
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                if is_inner:
                    # Inward-facing lumen normals
                    bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
                else:
                    # Outward-facing serosa normals
                    bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
        return ring_verts

    in_rings = _add_tube(is_inner=True)
    out_rings = _add_tube(is_inner=False)

    # Seal start (pylorus collar) and end rim cleanly between inner and outer walls!
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((out_rings[0][j], in_rings[0][j], in_rings[0][jn], out_rings[0][jn]))
        bm.faces.new((in_rings[-1][j], out_rings[-1][j], out_rings[-1][jn], in_rings[-1][jn]))

    for f in bm.faces:
        f.smooth = True

    me = bpy.data.meshes.new(name + '_Mesh')
    bm.to_mesh(me); bm.free()

    # Write parametric attributes cleanly
    def _set_f(aname, vals):
        a = me.attributes.new(aname, 'FLOAT', 'POINT')
        a.data.foreach_set('value', np.array(vals, dtype=np.float32))
    def _set_v(aname, vals):
        a = me.attributes.new(aname, 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', np.array(vals, dtype=np.float32).ravel())

    _set_f('int_s', v_s)
    _set_f('int_theta', v_th)
    _set_f('int_r0', v_r0)
    _set_f('int_is_inner', v_in)
    _set_v('int_rad', v_rad)

    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    obj = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.data.materials.append(make_intestine_mucosa_material(power_absorbed=power_absorbed))

    return {
        'organ': obj,
        'centerline_rest': pts,
        'ileocecal_pt': pts[-1].copy(),
        'frames_rest': (T, N, B),
        'lumen_radius': float(lumen_radius),
        'n_coils': float(n_coils),
    }


# ---------------------------------------------------------------------------
# 3. PYLORIC SPHINCTER, PLICAE CIRCULARES, SEGMENTATION & PERISTALSIS MOTILITY
# ---------------------------------------------------------------------------
def attach_pyloric_and_motility(handle, plicae_depth=0.0024, plicae_freq=68.0,
                                seg_freq=18.0, name='GULP_Intestine_Motility'):
    """Attach a lightweight, real-time Geometry Nodes stack to `handle['organ']` providing:
      - Circular `plicae circulares` (valves of Kerckring) mucosal folds inside the lumen
      - `PyloricOpen` (0..1): muscular pyloric sphincter constriction at `s in [0, 0.06]`
      - `SegPhase` & `SegAmp`: alternating rhythmic segmentation waves kneading along the coils
      - `PeriPos` & `PeriAmp`: slow propulsive peristaltic bolus wave (dilates ahead, pinches behind)
      - `BolusS` & `BolusStretch`: radial lumen expansion around a traveling bolus/object!
    """
    obj = handle['organ']
    for m in list(obj.modifiers):
        if m.name in (name, name + '_Subsurf'):
            obj.modifiers.remove(m)
    ng = bpy.data.node_groups.get(name + '_GN')
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(name + '_GN', 'GeometryNodeTree')
    Nn, Ln = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def _fs(sname, default, mn=-1e4, mx=1e4):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = float(default); s.min_value = float(mn); s.max_value = float(mx); return s

    _fs('PyloricOpen', 0.15, 0.0, 1.5)
    _fs('SegPhase', 0.0)
    _fs('SegAmp', 0.28, 0.0, 1.0)
    _fs('PeriPos', -0.15, -0.5, 1.5)
    _fs('PeriAmp', 0.45, 0.0, 1.5)
    _fs('BolusS', -0.20, -0.5, 1.5)
    _fs('BolusStretch', 0.55, 0.0, 2.0)
    _fs('PlicaeDepth', plicae_depth, 0.0, 0.02)

    gi, go = Nn.new('NodeGroupInput'), Nn.new('NodeGroupOutput')
    sp = Nn.new('GeometryNodeSetPosition')
    Ln(gi.outputs['Geometry'], sp.inputs['Geometry']); Ln(sp.outputs['Geometry'], go.inputs['Geometry'])

    def _att(aname, dt='FLOAT'):
        n = Nn.new('GeometryNodeInputNamedAttribute'); n.data_type = dt; n.inputs['Name'].default_value = aname
        return n.outputs['Attribute']
    def _m(op, a, b):
        n = Nn.new('ShaderNodeMath'); n.operation = op
        if isinstance(a, (int, float)): n.inputs[0].default_value = float(a)
        else: Ln(a, n.inputs[0])
        if isinstance(b, (int, float)): n.inputs[1].default_value = float(b)
        else: Ln(b, n.inputs[1])
        return n.outputs[0]
    def _u(op, a):
        n = Nn.new('ShaderNodeMath'); n.operation = op
        Ln(a, n.inputs[0]); return n.outputs[0]

    s = _att('int_s')
    th = _att('int_theta')
    r0 = _att('int_r0')
    is_in = _att('int_is_inner')
    rad = _att('int_rad', 'FLOAT_VECTOR')

    # 1. Pyloric sphincter pinch at s in [0.0, 0.07]: closed = -0.62*r0, open = +0.25*r0!
    pyl_env = _u('EXPONENT', _m('MULTIPLY', -0.5, _m('POWER', _m('DIVIDE', _m('SUBTRACT', s, 0.022), 0.024), 2.0)))
    pyl_fac = _m('ADD', -0.62, _m('MULTIPLY', gi.outputs['PyloricOpen'], 0.85))
    dr_pyl = _m('MULTIPLY', _m('MULTIPLY', pyl_env, pyl_fac), r0)

    # 2. Rhythmic segmentation contractions (alternating pinch/bulge rings along the coils!)
    #    Envelope stays 0 right at the pylorus so sphincter remains independent
    mid_env = Nn.new('ShaderNodeMapRange')
    mid_env.inputs['From Min'].default_value = 0.05; mid_env.inputs['From Max'].default_value = 0.14
    mid_env.inputs['To Min'].default_value = 0.0; mid_env.inputs['To Max'].default_value = 1.0
    Ln(s, mid_env.inputs['Value'])
    seg_wave = _m('MULTIPLY', _u('SINE', _m('MULTIPLY', s, 2.0 * math.pi * seg_freq)), _u('COSINE', gi.outputs['SegPhase']))
    dr_seg = _m('MULTIPLY', _m('MULTIPLY', _m('MULTIPLY', seg_wave, gi.outputs['SegAmp']), mid_env.outputs['Result']), r0)

    # 3. Propulsive peristaltic wave (Gaussian pinch behind `PeriPos`, smooth dilation right at/ahead of `PeriPos`!)
    ds_pinch = _m('DIVIDE', _m('SUBTRACT', s, _m('SUBTRACT', gi.outputs['PeriPos'], 0.045)), 0.032)
    g_pinch = _u('EXPONENT', _m('MULTIPLY', -0.5, _m('POWER', ds_pinch, 2.0)))
    ds_dil = _m('DIVIDE', _m('SUBTRACT', s, _m('ADD', gi.outputs['PeriPos'], 0.015)), 0.042)
    g_dil = _u('EXPONENT', _m('MULTIPLY', -0.5, _m('POWER', ds_dil, 2.0)))
    dr_peri = _m('MULTIPLY', _m('MULTIPLY', _m('SUBTRACT', _m('MULTIPLY', 0.42, g_dil), _m('MULTIPLY', 0.48, g_pinch)), gi.outputs['PeriAmp']), r0)

    # 4. Localized bolus distension bulge at `BolusS`
    ds_bol = _m('DIVIDE', _m('SUBTRACT', s, gi.outputs['BolusS']), 0.038)
    g_bol = _u('EXPONENT', _m('MULTIPLY', -0.5, _m('POWER', ds_bol, 2.0)))
    dr_bol = _m('MULTIPLY', _m('MULTIPLY', g_bol, gi.outputs['BolusStretch']), r0)

    # 5. Circular plicae circulares (valves of Kerckring): crescentic wavy ridges strictly on INNER mucosa,
    #    which gently efface/flatten slightly wherever the bolus stretches the wall!
    efface = _m('SUBTRACT', 1.0, _m('MULTIPLY', 0.55, g_bol))
    plic_ph = _m('ADD', _m('MULTIPLY', s, 2.0 * math.pi * plicae_freq), _m('MULTIPLY', 0.55, _u('SINE', _m('MULTIPLY', th, 2.0))))
    # Crescentic asymmetry (folds wrap ~75% of lumen circumference cleanly like real anatomy!)
    cresc = _m('ADD', 0.65, _m('MULTIPLY', 0.35, _u('COSINE', _m('ADD', th, _m('MULTIPLY', s, 14.0)))))
    dr_plic = _m('MULTIPLY', _m('MULTIPLY', _m('MULTIPLY', _u('SINE', plic_ph), cresc), _m('MULTIPLY', gi.outputs['PlicaeDepth'], efface)), _m('MULTIPLY', -1.0, is_in))

    dr_tot = _m('ADD', _m('ADD', _m('ADD', dr_pyl, dr_seg), _m('ADD', dr_peri, dr_bol)), dr_plic)
    v_off = Nn.new('ShaderNodeVectorMath'); v_off.operation = 'SCALE'
    Ln(rad, v_off.inputs[0]); Ln(dr_tot, v_off.inputs['Scale'])
    Ln(v_off.outputs['Vector'], sp.inputs['Offset'])

    mod = obj.modifiers.new(name, 'NODES'); mod.node_group = ng
    sub = obj.modifiers.new(name + '_Subsurf', 'SUBSURF'); sub.levels = 1; sub.render_levels = 1
    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}
    handle['motility_mod'] = mod
    handle['motility_socks'] = socks
    handle['subsurf'] = sub
    return handle


def eval_centerline(handle, s, dg=None):
    """Evaluate exact live 3D world position & forward tangent along the coiled intestine at `s in [0, 1]`,
    automatically accounting for character spine bending / armature deformation!"""
    s = max(0.0, min(1.0, float(s)))
    obj = handle['organ']
    pts_rest = handle['centerline_rest']
    n = len(pts_rest)
    f = s * (n - 1)
    i0 = min(n - 2, int(f))
    a = f - i0
    p_rest = (1.0 - a) * pts_rest[i0] + a * pts_rest[i0 + 1]
    t_rest = pts_rest[min(n - 1, i0 + 1)] - pts_rest[max(0, i0)]
    t_rest = t_rest / max(np.linalg.norm(t_rest), 1e-8)

    # If skinned to an armature, sample the live evaluated inner ring vertices at `i0` for exact bent world position!
    has_arm = any(m.type == 'ARMATURE' and m.show_viewport for m in obj.modifiers)
    if has_arm:
        dg = dg or bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        # Compute ring stride from rest vertex count: `n_seg = len(verts) // (2 * n)`
        n_seg = max(1, len(obj.data.vertices) // (2 * n))
        if len(me.vertices) >= len(obj.data.vertices):
            # Subsurf changes vertex indices, so use base mesh vertices if unsubdivided or fallback to world transform
            pass
        ev.to_mesh_clear()
        # Cleanest exact live bone-space interpolation: blend vertex-group bone transforms from ring `i0`!
        rig = next((m.object for m in obj.modifiers if m.type == 'ARMATURE' and m.object), None)
        if rig is not None:
            v_idx = min(len(obj.data.vertices) - 1, i0 * n_seg)
            v_ref = obj.data.vertices[v_idx]
            p_world = Vector((0.0, 0.0, 0.0))
            w_tot = 0.0
            mw_o = obj.matrix_world
            mw_r = rig.matrix_world
            for g in v_ref.groups:
                bname = obj.vertex_groups[g.group].name
                pb = rig.pose.bones.get(bname)
                rb = rig.data.bones.get(bname)
                if pb is None or rb is None:
                    continue
                # Transform rest point through exact live bone delta matrix!
                delta = mw_r @ pb.matrix @ rb.matrix_local.inverted() @ mw_r.inverted()
                p_world += g.weight * (delta @ (mw_o @ Vector(p_rest)))
                w_tot += g.weight
            if w_tot > 1e-4:
                return np.array(p_world / w_tot, dtype=np.float64), t_rest
    return np.array(obj.matrix_world @ Vector(p_rest), dtype=np.float64), t_rest


def set_motility(handle, pyloric_open=0.15, seg_phase=0.0, seg_amp=0.28,
                 peri_pos=-0.15, peri_amp=0.45, bolus_s=-0.20, bolus_stretch=0.55,
                 belly_handle=None):
    """Set live motility parameters (and optionally sync external lower-belly traveling bulge!)."""
    mod, socks = handle['motility_mod'], handle['motility_socks']
    for k, val in (
        ('PyloricOpen', pyloric_open), ('SegPhase', seg_phase), ('SegAmp', seg_amp),
        ('PeriPos', peri_pos), ('PeriAmp', peri_amp),
        ('BolusS', bolus_s), ('BolusStretch', bolus_stretch),
    ):
        mod[socks[k]] = float(val)
    handle['organ'].update_tag()

    if belly_handle is not None:
        bmod, bsocks = belly_handle['mod'], belly_handle['socks']
        if 0.0 <= bolus_s <= 1.0:
            pw, _ = eval_centerline(handle, bolus_s)
            bmod[bsocks['BulgePos']] = (float(pw[0]), float(pw[1]), float(pw[2]))
            # Taper bulge smoothly at entry & exit
            env = math.sin(math.pi * max(0.0, min(1.0, bolus_s))) ** 0.55
            bmod[bsocks['BulgeAmp']] = float(belly_handle['peak_m'] * env * max(0.25, bolus_stretch))
        else:
            bmod[bsocks['BulgeAmp']] = 0.0
        belly_handle['body'].update_tag()


def key_motility(handle, frame, pyloric_open=0.15, seg_phase=0.0, seg_amp=0.28,
                 peri_pos=-0.15, peri_amp=0.45, bolus_s=-0.20, bolus_stretch=0.55,
                 belly_handle=None):
    """Keyframe all intestine motility channels (and traveling lower-belly bulge if coupled!)."""
    set_motility(handle, pyloric_open=pyloric_open, seg_phase=seg_phase, seg_amp=seg_amp,
                 peri_pos=peri_pos, peri_amp=peri_amp, bolus_s=bolus_s,
                 bolus_stretch=bolus_stretch, belly_handle=belly_handle)
    mod, socks = handle['motility_mod'], handle['motility_socks']
    for k in ('PyloricOpen', 'SegPhase', 'SegAmp', 'PeriPos', 'PeriAmp', 'BolusS', 'BolusStretch'):
        mod.keyframe_insert(data_path=f'["{socks[k]}"]', frame=frame)
    if belly_handle is not None:
        bmod, bsocks = belly_handle['mod'], belly_handle['socks']
        for k in ('BulgePos', 'BulgeAmp'):
            bmod.keyframe_insert(data_path=f'["{bsocks[k]}"]', frame=frame)


# ---------------------------------------------------------------------------
# 4. TRAVELING SUB-UMBILICAL LOWER-BELLY BULGE COUPLING
# ---------------------------------------------------------------------------
def couple_lower_belly_bulge(body_mesh, rig, peak_m=0.022, radius_m=0.068,
                             name='GULP_Intestine_BellyBulge'):
    """Attach a smooth C2 traveling lower-abdomen bulge in REST SPACE (BEFORE Armature!) that follows
    a world-space `BulgePos` gliding along the coiled intestine in ANY rig pose, location, rotation, or scale."""
    rig = GC.find_rig(body_mesh, rig)
    z_top, z_bot = 1.12, 0.87
    if rig is not None:
        z_top = float(GC.rest_bone_tail_in_body(body_mesh, rig, ('abdomenUpper', 'abdomenLower', 'spine'), (0, 0, 1.12)).z)
        z_bot = float(GC.rest_bone_head_in_body(body_mesh, rig, ('pelvis', 'hip'), (0, 0, 0.97)).z) - 0.10

    vg = body_mesh.vertex_groups.get('GULP_LowerBellyMask')
    if vg is not None:
        body_mesh.vertex_groups.remove(vg)
    vg = body_mesh.vertex_groups.new(name='GULP_LowerBellyMask')

    cnt = 0
    for v in body_mesh.data.vertices:
        p = v.co
        if p.z < z_bot or p.z > z_top or abs(p.x) > 0.165 or p.y > 0.010:
            continue
        uz = (p.z - z_bot) / max(z_top - z_bot, 1e-4)
        wz = math.sin(math.pi * uz) ** 1.1
        wx = math.exp(-0.5 * (p.x / 0.105) ** 2)
        wy = float(np.clip((-p.y - 0.020) / 0.068, 0.0, 1.0))
        w = wz * wx * wy
        if w > 0.01:
            vg.add([v.index], float(min(1.0, w)), 'REPLACE'); cnt += 1

    # Bone-parented spine frame empty maps live world-space `BulgePos` straight back into `body_mesh` rest space!
    frame_emp = GC.ensure_bone_frame_empty(
        rig, ('spine', 'abdomenLower', 'pelvis', 'hip'), f'GULP_SpineFrame_{body_mesh.name}'
    )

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
    sb = ng.interface.new_socket('BulgePos', in_out='INPUT', socket_type='NodeSocketVector')
    sb.default_value = (0.0, -0.05, 1.0)
    sa = ng.interface.new_socket('BulgeAmp', in_out='INPUT', socket_type='NodeSocketFloat')
    sa.default_value = 0.0; sa.min_value = 0.0; sa.max_value = 0.15

    gi, go = Nn.new('NodeGroupInput'), Nn.new('NodeGroupOutput')
    sp = Nn.new('GeometryNodeSetPosition')
    Ln(gi.outputs['Geometry'], sp.inputs['Geometry']); Ln(sp.outputs['Geometry'], go.inputs['Geometry'])
    pos = Nn.new('GeometryNodeInputPosition')
    att = Nn.new('GeometryNodeInputNamedAttribute'); att.data_type = 'FLOAT'; att.inputs['Name'].default_value = 'GULP_LowerBellyMask'

    # Transform world-space `BulgePos` into rest space via inverse of live `frame_emp` world transform!
    oi = Nn.new('GeometryNodeObjectInfo'); oi.transform_space = 'ORIGINAL'
    oi.inputs['Object'].default_value = frame_emp
    comb_m = Nn.new('FunctionNodeCombineTransform')
    Ln(oi.outputs['Location'], comb_m.inputs['Translation'])
    Ln(oi.outputs['Rotation'], comb_m.inputs['Rotation'])
    Ln(oi.outputs['Scale'], comb_m.inputs['Scale'])
    inv_m = Nn.new('FunctionNodeInvertMatrix')
    Ln(comb_m.outputs['Transform'], inv_m.inputs['Matrix'])
    bp_rest = Nn.new('FunctionNodeTransformPoint')
    Ln(gi.outputs['BulgePos'], bp_rest.inputs['Vector'])
    Ln(inv_m.outputs['Matrix'], bp_rest.inputs['Transform'])

    diff = Nn.new('ShaderNodeVectorMath'); diff.operation = 'SUBTRACT'
    Ln(pos.outputs['Position'], diff.inputs[0]); Ln(bp_rest.outputs['Vector'], diff.inputs[1])
    sep = Nn.new('ShaderNodeSeparateXYZ'); Ln(diff.outputs['Vector'], sep.inputs['Vector'])
    d_xz = Nn.new('ShaderNodeCombineXYZ'); Ln(sep.outputs['X'], d_xz.inputs['X']); Ln(sep.outputs['Z'], d_xz.inputs['Z'])
    dist = Nn.new('ShaderNodeVectorMath'); dist.operation = 'LENGTH'; Ln(d_xz.outputs['Vector'], dist.inputs[0])

    r_norm = Nn.new('ShaderNodeMath'); r_norm.operation = 'DIVIDE'
    Ln(dist.outputs['Value'], r_norm.inputs[0]); r_norm.inputs[1].default_value = float(radius_m)
    r_sq = Nn.new('ShaderNodeMath'); r_sq.operation = 'POWER'; Ln(r_norm.outputs['Value'], r_sq.inputs[0]); r_sq.inputs[1].default_value = 2.0
    g_arg = Nn.new('ShaderNodeMath'); g_arg.operation = 'MULTIPLY'; g_arg.inputs[0].default_value = -0.5; Ln(r_sq.outputs['Value'], g_arg.inputs[1])
    g_val = Nn.new('ShaderNodeMath'); g_val.operation = 'EXPONENT'; Ln(g_arg.outputs['Value'], g_val.inputs[0])

    sc1 = Nn.new('ShaderNodeMath'); sc1.operation = 'MULTIPLY'; Ln(g_val.outputs['Value'], sc1.inputs[0]); Ln(att.outputs['Attribute'], sc1.inputs[1])
    sc2 = Nn.new('ShaderNodeMath'); sc2.operation = 'MULTIPLY'; Ln(sc1.outputs['Value'], sc2.inputs[0]); Ln(gi.outputs['BulgeAmp'], sc2.inputs[1])

    v_off = Nn.new('ShaderNodeVectorMath'); v_off.operation = 'SCALE'
    v_off.inputs[0].default_value = (0.0, -0.99, -0.12)
    Ln(sc2.outputs['Value'], v_off.inputs['Scale'])
    Ln(v_off.outputs['Vector'], sp.inputs['Offset'])

    mod = body_mesh.modifiers.new(name, 'NODES'); mod.node_group = ng
    csm = body_mesh.modifiers.new(name + '_Smooth', 'CORRECTIVE_SMOOTH')
    csm.vertex_group = 'GULP_LowerBellyMask'; csm.factor = 0.50; csm.iterations = 4
    GC.move_before_armature(body_mesh, [name, name + '_Smooth'])

    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}
    print(f'[gulp_intestine] Coupled rest-space lower-belly bulge on {body_mesh.name}: {cnt} verts in z=[{z_bot:.3f}, {z_top:.3f}]', flush=True)
    GC.require_mask(cnt, 'couple_lower_belly_bulge', body_mesh.name)
    return dict(body=body_mesh, mod=mod, socks=socks, smooth=csm, frame_empty=frame_emp, peak_m=float(peak_m))


# ---------------------------------------------------------------------------
# 5. ANATOMICAL LARGE INTESTINE (CECUM -> ASCENDING -> TRANSVERSE -> DESCENDING -> SIGMOID -> RECTUM)
# ---------------------------------------------------------------------------
def _generate_large_intestine_spline(ileocecal_pt, top_z, width_x=0.185, depth_y=0.050, n_pts=200):
    """Generate an anatomically framed colon centerline surrounding the small intestine:
      Cecum (lower right, -X) -> Ascending Colon (right flank) -> Hepatic Flexure ->
      Transverse Colon (draping across just below stomach) -> Splenic Flexure (high left, +X) ->
      Descending Colon (left flank) -> S-shaped Sigmoid Colon -> Rectum (posterior midline).
    Character faces -Y with +Z up => -X is anatomical RIGHT, +X is anatomical LEFT."""
    ic = np.asarray(ileocecal_pt, dtype=np.float64)
    rx = float(width_x) * 0.50
    y0 = float(ic[1])
    z_bot = float(ic[2])
    z_top = float(top_z)
    hz = max(0.08, z_top - z_bot)

    ctrl = [
        # Blind cecal pouch hanging slightly below ileocecal junction on lower right (-X)
        (-0.92 * rx, y0 - 0.14 * depth_y, z_bot - 0.024),
        (-0.96 * rx, y0 - 0.08 * depth_y, z_bot + 0.002),  # Ileocecal valve entry level
        # Ascending colon up right flank
        (-1.00 * rx, y0 + 0.12 * depth_y, z_bot + 0.34 * hz),
        (-0.98 * rx, y0 + 0.22 * depth_y, z_bot + 0.68 * hz),
        # Hepatic flexure (right bend under liver)
        (-0.90 * rx, y0 + 0.10 * depth_y, z_top - 0.012),
        (-0.56 * rx, y0 - 0.38 * depth_y, z_top - 0.018),
        # Transverse colon draping anteriorly across below stomach with natural mild U-dip
        ( 0.00,      y0 - 0.56 * depth_y, z_top - 0.026),
        ( 0.58 * rx, y0 - 0.34 * depth_y, z_top - 0.012),
        # Splenic flexure (slightly higher & posterior on anatomical left +X)
        ( 0.94 * rx, y0 + 0.14 * depth_y, z_top + 0.006),
        # Descending colon down left flank
        ( 0.98 * rx, y0 + 0.24 * depth_y, z_bot + 0.64 * hz),
        ( 0.94 * rx, y0 + 0.16 * depth_y, z_bot + 0.28 * hz),
        # S-shaped sigmoid colon sweeping medially & posteriorly into pelvic basin
        ( 0.78 * rx, y0 - 0.14 * depth_y, z_bot + 0.02 * hz),
        ( 0.38 * rx, y0 - 0.22 * depth_y, z_bot - 0.018),
        ( 0.14 * rx, y0 + 0.08 * depth_y, z_bot - 0.036),
        # Rectum descending along posterior midline sacrum
        ( 0.00,      y0 + 0.32 * depth_y, z_bot - 0.058),
        ( 0.00,      y0 + 0.36 * depth_y, z_bot - 0.088),
    ]
    return _catmull_rom_sample(ctrl, n_pts=n_pts)


def make_colon_mucosa_material(name='GULP_Colon_Mucosa'):
    """Anatomical large-intestine serosa/mucosa shader: deeper rose-mauve colonic wall with
    pale muscular `taenia coli` longitudinal ribbon tint and fine mesenteric arcades."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    Nn, Ln = nt.nodes, nt.links.new
    Nn.clear()

    out = Nn.new('ShaderNodeOutputMaterial')
    bsdf = Nn.new('ShaderNodeBsdfPrincipled')
    Ln(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tc = Nn.new('ShaderNodeTexCoord')
    att_th = Nn.new('ShaderNodeAttribute'); att_th.attribute_name = 'int_theta'

    nz = Nn.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 95.0; nz.inputs['Detail'].default_value = 5.0
    Ln(tc.outputs['Object'], nz.inputs['Vector'])

    nz_v = Nn.new('ShaderNodeTexVoronoi'); nz_v.feature = 'DISTANCE_TO_EDGE'
    nz_v.inputs['Scale'].default_value = 34.0
    Ln(tc.outputs['Object'], nz_v.inputs['Vector'])
    vr = Nn.new('ShaderNodeMapRange')
    vr.inputs['From Min'].default_value = 0.0; vr.inputs['From Max'].default_value = 0.06
    vr.inputs['To Min'].default_value = 1.0; vr.inputs['To Max'].default_value = 0.0
    Ln(nz_v.outputs['Distance'], vr.inputs['Value'])

    # Subtle pale longitudinal taenia coli band highlight at 3-fold symmetry (`cos(3 * theta) > 0.85`)
    m3 = Nn.new('ShaderNodeMath'); m3.operation = 'MULTIPLY'
    Ln(att_th.outputs['Fac'], m3.inputs[0]); m3.inputs[1].default_value = 3.0
    c3 = Nn.new('ShaderNodeMath'); c3.operation = 'COSINE'
    Ln(m3.outputs['Value'], c3.inputs[0])
    taen = Nn.new('ShaderNodeMapRange')
    taen.inputs['From Min'].default_value = 0.72; taen.inputs['From Max'].default_value = 0.96
    taen.inputs['To Min'].default_value = 0.0; taen.inputs['To Max'].default_value = 0.42
    Ln(c3.outputs['Value'], taen.inputs['Value'])

    c_base = Nn.new('ShaderNodeMix'); c_base.data_type = 'RGBA'
    c_base.inputs['A'].default_value = (0.36, 0.13, 0.14, 1.0)
    c_base.inputs['B'].default_value = (0.50, 0.20, 0.19, 1.0)
    Ln(nz.outputs['Fac'], c_base.inputs['Factor'])

    c_taen = Nn.new('ShaderNodeMix'); c_taen.data_type = 'RGBA'
    c_taen.inputs['B'].default_value = (0.68, 0.42, 0.38, 1.0)  # pale smooth-muscle taenia coli band
    Ln(taen.outputs['Result'], c_taen.inputs['Factor'])
    Ln(c_base.outputs['Result'], c_taen.inputs['A'])

    c_fin = Nn.new('ShaderNodeMix'); c_fin.data_type = 'RGBA'
    c_fin.inputs['B'].default_value = (0.20, 0.03, 0.04, 1.0)
    vs = Nn.new('ShaderNodeMath'); vs.operation = 'MULTIPLY'
    Ln(vr.outputs['Result'], vs.inputs[0]); vs.inputs[1].default_value = 0.45
    Ln(vs.outputs['Value'], c_fin.inputs['Factor'])
    Ln(c_taen.outputs['Result'], c_fin.inputs['A'])
    Ln(c_fin.outputs['Result'], bsdf.inputs['Base Color'])

    bsdf.inputs['Roughness'].default_value = 0.26
    bsdf.inputs['Specular IOR Level'].default_value = 0.42
    bsdf.inputs['Coat Weight'].default_value = 0.36
    bsdf.inputs['Coat Roughness'].default_value = 0.16
    bsdf.inputs['Subsurface Weight'].default_value = 0.14
    bsdf.inputs['Subsurface Scale'].default_value = 0.005
    bsdf.inputs['Subsurface Radius'].default_value = (0.95, 0.26, 0.22)

    bmp = Nn.new('ShaderNodeBump')
    bmp.inputs['Strength'].default_value = 0.22; bmp.inputs['Distance'].default_value = 0.0014
    Ln(nz.outputs['Fac'], bmp.inputs['Height'])
    Ln(bmp.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def build_large_intestine(ileocecal_pt, top_z, width_x=0.185, depth_y=0.050,
                          lumen_radius=0.021, wall_thickness=0.0032, n_rings=190, n_seg=28,
                          name='GULP_Large_Intestine', collection=None):
    """Build a double-walled anatomical large intestine (cecum -> ascending -> transverse ->
    descending -> sigmoid -> rectum) framing the small intestine with rounded cecal blind dome."""
    pts = _generate_large_intestine_spline(ileocecal_pt, top_z=top_z, width_x=width_x,
                                           depth_y=depth_y, n_pts=n_rings)
    T, N, B = _bishop_frames(pts)

    bm = bmesh.new()
    v_s, v_th, v_rad, v_r0, v_in = [], [], [], [], []

    def _add_tube(is_inner):
        ring_verts = []
        for i in range(n_rings):
            s = i / float(n_rings - 1)
            # Rounded cecal blind cap at s=0..0.04, wide cecum/ascending (~1.18x), tapering gently
            # through transverse/descending (~0.95x) -> sigmoid (~0.76x) -> slight rectal ampulla (~0.84x)
            cecal_cap = 0.22 + 0.78 * math.sin(min(1.0, s / 0.04) * 0.5 * math.pi)
            caliber = 1.18 - 0.42 * (s ** 0.9) + 0.10 * math.exp(-((s - 0.94) / 0.06) ** 2)
            r_loc = lumen_radius * cecal_cap * caliber
            r_use = r_loc if is_inner else (r_loc + wall_thickness)
            ring = []
            for j in range(n_seg):
                th = 2.0 * math.pi * j / float(n_seg)
                rad = math.cos(th) * N[i] + math.sin(th) * B[i]
                co = pts[i] + r_use * rad
                v = bm.verts.new(Vector(co))
                ring.append(v)
                v_s.append(s); v_th.append(th); v_rad.append(tuple(rad))
                v_r0.append(r_loc); v_in.append(1.0 if is_inner else 0.0)
            ring_verts.append(ring)
        for i in range(n_rings - 1):
            r0, r1 = ring_verts[i], ring_verts[i + 1]
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                if is_inner:
                    bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
                else:
                    bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
        return ring_verts

    in_rings = _add_tube(is_inner=True)
    out_rings = _add_tube(is_inner=False)
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((out_rings[0][j], in_rings[0][j], in_rings[0][jn], out_rings[0][jn]))
        bm.faces.new((in_rings[-1][j], out_rings[-1][j], out_rings[-1][jn], in_rings[-1][jn]))
    for f in bm.faces:
        f.smooth = True

    me = bpy.data.meshes.new(name + '_Mesh')
    bm.to_mesh(me); bm.free()
    for aname, vals in (('int_s', v_s), ('int_theta', v_th), ('int_r0', v_r0), ('int_is_inner', v_in)):
        a = me.attributes.new(aname, 'FLOAT', 'POINT')
        a.data.foreach_set('value', np.array(vals, dtype=np.float32))
    a_r = me.attributes.new('int_rad', 'FLOAT_VECTOR', 'POINT')
    a_r.data.foreach_set('vector', np.array(v_rad, dtype=np.float32).ravel())

    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    obj = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.data.materials.append(make_colon_mucosa_material())

    return {
        'organ': obj,
        'centerline_rest': pts,
        'frames_rest': (T, N, B),
        'lumen_radius': float(lumen_radius),
    }


def attach_colon_haustra_motility(colon_handle, n_haustra=26.0, haustra_depth=0.26,
                                  taenia_pinch=0.14, name='GULP_Colon_Haustra'):
    """Attach characteristic colonic **haustra** (3-lobe sacculated pouches pinched by 3 taenia
    coli longitudinal ribbons) + slower haustral churning & mass-movement bolus progression!"""
    obj = colon_handle['organ']
    for m in list(obj.modifiers):
        if m.name in (name, name + '_Subsurf'):
            obj.modifiers.remove(m)
    ng = bpy.data.node_groups.get(name + '_GN')
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(name + '_GN', 'GeometryNodeTree')
    Nn, Ln = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def _fs(sname, default):
        s = ng.interface.new_socket(sname, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = float(default); return s

    _fs('HaustraPhase', 0.0)
    _fs('ChurnAmp', 0.14)
    _fs('MassPos', -0.20)
    _fs('MassStretch', 0.35)

    gi, go = Nn.new('NodeGroupInput'), Nn.new('NodeGroupOutput')
    sp = Nn.new('GeometryNodeSetPosition')
    Ln(gi.outputs['Geometry'], sp.inputs['Geometry']); Ln(sp.outputs['Geometry'], go.inputs['Geometry'])

    def _att(aname, dt='FLOAT'):
        n = Nn.new('GeometryNodeInputNamedAttribute'); n.data_type = dt; n.inputs['Name'].default_value = aname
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

    s = _att('int_s'); th = _att('int_theta'); r0 = _att('int_r0'); rad = _att('int_rad', 'FLOAT_VECTOR')

    # Fade haustra cleanly out in the smooth rectum (s > 0.88) & cecal tip (s < 0.03)
    env_r = Nn.new('ShaderNodeMapRange')
    env_r.inputs['From Min'].default_value = 0.84; env_r.inputs['From Max'].default_value = 0.94
    env_r.inputs['To Min'].default_value = 1.0; env_r.inputs['To Max'].default_value = 0.0
    Ln(s, env_r.inputs['Value'])
    env_c = Nn.new('ShaderNodeMapRange')
    env_c.inputs['From Min'].default_value = 0.01; env_c.inputs['From Max'].default_value = 0.06
    env_c.inputs['To Min'].default_value = 0.0; env_c.inputs['To Max'].default_value = 1.0
    Ln(s, env_c.inputs['Value'])
    h_env = _m('MULTIPLY', env_r.outputs['Result'], env_c.outputs['Result'])

    # 3 longitudinal taenia coli grooves (`-taenia_pinch * max(0, cos(3*th))^3`)
    c3 = _u('COSINE', _m('MULTIPLY', th, 3.0))
    t_groove = _m('MULTIPLY', -taenia_pinch, _m('POWER', _m('MAXIMUM', c3, 0.0), 3.0))

    # Segmented haustral pouches bulging BETWEEN the taenia bands (`(1 - 0.5*max(0,cos(3*th))) * sin(2pi*n_h*s)`)
    h_pouch_raw = _u('SINE', _m('MULTIPLY', s, 2.0 * math.pi * n_haustra))
    # Slow living haustral churning wave modulating pouch fullness
    churn = _m('ADD', 1.0, _m('MULTIPLY', gi.outputs['ChurnAmp'], _u('SINE', _m('SUBTRACT', _m('MULTIPLY', s, 18.0), gi.outputs['HaustraPhase']))))
    between_taenia = _m('SUBTRACT', 1.0, _m('MULTIPLY', 0.55, _m('MAXIMUM', c3, 0.0)))
    dr_haus = _m('MULTIPLY', _m('ADD', t_groove, _m('MULTIPLY', _m('MULTIPLY', h_pouch_raw, between_taenia), _m('MULTIPLY', haustra_depth, churn))), _m('MULTIPLY', h_env, r0))

    # Localized slow mass-movement bulge at `MassPos`
    ds_m = _m('DIVIDE', _m('SUBTRACT', s, gi.outputs['MassPos']), 0.045)
    g_m = _u('EXPONENT', _m('MULTIPLY', -0.5, _m('POWER', ds_m, 2.0)))
    dr_mass = _m('MULTIPLY', _m('MULTIPLY', g_m, gi.outputs['MassStretch']), r0)

    v_off = Nn.new('ShaderNodeVectorMath'); v_off.operation = 'SCALE'
    Ln(rad, v_off.inputs[0]); Ln(_m('ADD', dr_haus, dr_mass), v_off.inputs['Scale'])
    Ln(v_off.outputs['Vector'], sp.inputs['Offset'])

    mod = obj.modifiers.new(name, 'NODES'); mod.node_group = ng
    sub = obj.modifiers.new(name + '_Subsurf', 'SUBSURF'); sub.levels = 1; sub.render_levels = 1
    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}
    colon_handle['haustra_mod'] = mod
    colon_handle['haustra_socks'] = socks
    colon_handle['subsurf'] = sub
    return colon_handle


# ---------------------------------------------------------------------------
# 6. 80-90% ABSORPTION + SOLIDIFICATION + RED BIO-ELECTRIC "POWERS ABSORBED" SURGE
# ---------------------------------------------------------------------------
def absorption_profile(u_total, split_u=0.65):
    """Unified physiological absorption & solidification profile along `u_total in [0, 1]`:
      - `u in [0.00, 0.65]`: Small intestine (duodenum -> jejunum -> ileum)
          * Absorbs ~84% of fluid chyme volume (`vol_frac: 1.00 -> 0.16`)!
          * Fires strong red bio-electric absorption surge (`surge_env` peaks across jejunum/ileum)!
      - `u in [0.65, 1.00]`: Large intestine (cecum -> ascending -> transverse -> descending -> sigmoid)
          * Absorbs remaining water (`vol_frac: 0.16 -> 0.11`, **89% total reduction**!)
          * Solidifies viscous chyme paste into firm matte solid mass (`solid_fac: 0.45 -> 1.00`)!
    Returns `(vol_frac, solid_fac, surge_env, is_colon, s_local)`."""
    u = max(0.0, min(1.0, float(u_total)))
    if u <= split_u:
        s_si = u / max(split_u, 1e-6)
        # Smooth sigmoid-like 84% volume extraction across jejunum & ileum
        abs_t = s_si * s_si * (3.0 - 2.0 * s_si)
        vol_frac = 1.00 - 0.84 * abs_t
        solid_fac = 0.45 * (s_si ** 1.35)
        # Red bio-electric absorption surge peaks strongly across jejunum & ileum (`s_si in [0.08, 0.94]`)
        surge_env = math.sin(math.pi * max(0.0, min(1.0, (s_si - 0.04) / 0.92))) ** 0.75
        return vol_frac, solid_fac, surge_env, False, s_si
    else:
        s_li = (u - split_u) / max(1.0 - split_u, 1e-6)
        # Final colonic water extraction (16% -> 11% total volume!) + thickening -> solidification!
        vol_frac = 0.16 - 0.05 * (s_li * s_li * (3.0 - 2.0 * s_li))
        solid_fac = 0.45 + 0.55 * (s_li * s_li * (3.0 - 2.0 * s_li))
        # Subtle fading residual electric crackle right at the cecum/proximal ascending colon
        surge_env = 0.22 * math.exp(-((s_li) / 0.14) ** 2)
        return vol_frac, solid_fac, surge_env, True, s_li


def _make_chyme_material(name='GULP_Chyme_Material'):
    """Dynamic chyme shader driven by `GULP_Absorption_Surge_Clock['SolidFac']`:
      - SolidFac=0.0 (duodenum): glistening translucent golden-amber digestive liquid
      - SolidFac=0.5 (ileum):    thick cloudy viscous paste
      - SolidFac=1.0 (colon):    darker, matte, firm solidified fecal bolus!"""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree; Nn, Ln = nt.nodes, nt.links.new; Nn.clear()
    out = Nn.new('ShaderNodeOutputMaterial')
    bsdf = Nn.new('ShaderNodeBsdfPrincipled')
    Ln(bsdf.outputs['BSDF'], out.inputs['Surface'])

    clk = Nn.new('ShaderNodeGroup')
    clk.node_tree = bpy.data.node_groups.get('GULP_Absorption_Surge_Clock') or _get_or_create_surge_clock()
    sf = clk.outputs['SolidFac']

    tc = Nn.new('ShaderNodeTexCoord')
    nz = Nn.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 32.0; nz.inputs['Detail'].default_value = 4.0
    Ln(tc.outputs['Object'], nz.inputs['Vector'])

    c_mix = Nn.new('ShaderNodeMix'); c_mix.data_type = 'RGBA'
    c_mix.inputs['A'].default_value = (0.78, 0.44, 0.06, 1.0)  # rich honey-amber liquid chyme
    c_mix.inputs['B'].default_value = (0.14, 0.075, 0.038, 1.0) # dark firm matte solid colon bolus
    Ln(sf, c_mix.inputs['Factor']); Ln(c_mix.outputs['Result'], bsdf.inputs['Base Color'])

    r_mr = Nn.new('ShaderNodeMapRange'); r_mr.inputs['To Min'].default_value = 0.06; r_mr.inputs['To Max'].default_value = 0.78
    Ln(sf, r_mr.inputs['Value']); Ln(r_mr.outputs['Result'], bsdf.inputs['Roughness'])

    tr_mr = Nn.new('ShaderNodeMapRange'); tr_mr.inputs['To Min'].default_value = 0.62; tr_mr.inputs['To Max'].default_value = 0.0
    Ln(sf, tr_mr.inputs['Value']); Ln(tr_mr.outputs['Result'], bsdf.inputs['Transmission Weight'])

    ct_mr = Nn.new('ShaderNodeMapRange'); ct_mr.inputs['To Min'].default_value = 0.85; ct_mr.inputs['To Max'].default_value = 0.04
    Ln(sf, ct_mr.inputs['Value']); Ln(ct_mr.outputs['Result'], bsdf.inputs['Coat Weight'])

    # Subtle golden emission strictly while thin liquid (fades to 0 as it thickens/solidifies) so amber stream gleams inside lumen!
    em_mr = Nn.new('ShaderNodeMapRange'); em_mr.inputs['To Min'].default_value = 0.18; em_mr.inputs['To Max'].default_value = 0.0
    Ln(sf, em_mr.inputs['Value'])
    bsdf.inputs['Emission Color'].default_value = (0.95, 0.56, 0.10, 1.0)
    Ln(em_mr.outputs['Result'], bsdf.inputs['Emission Strength'])

    bmp = Nn.new('ShaderNodeBump'); bmp.inputs['Strength'].default_value = 0.34; bmp.inputs['Distance'].default_value = 0.0020
    Ln(nz.outputs['Fac'], bmp.inputs['Height']); Ln(bmp.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def _build_surge_filaments(si_pts, chest_top_z, name='GULP_PowerSurge_Filaments', collection=None):
    """Build branching 3D crimson bio-electric mesenteric/aortic energy tendrils racing OUT of
    the absorbing small intestine coils inward toward the abdominal aorta & climbing upward
    toward the chest/heart (for the 'powers absorbed' visual surge!)."""
    bm = bmesh.new()
    v_u = []
    # Weave branching crimson electric filaments right along the anterior mesenteric surface climbing
    # cleanly in front of the coils & stomach toward her heart/chest so they stay unobstructed!
    p_mid = si_pts.mean(axis=0)
    aorta_x = 0.0
    aorta_y = float(si_pts[:, 1].min()) - 0.014

    def _add_strand(pts3, r_base=0.0016, n_seg=6):
        T, N, B = _bishop_frames(pts3)
        rings = []
        m = len(pts3)
        for i in range(m):
            u = i / float(max(1, m - 1))
            # Taper softly at origin & tip
            r = r_base * (0.45 + 0.55 * math.sin(math.pi * u))
            ring = []
            for j in range(n_seg):
                th = 2.0 * math.pi * j / float(n_seg)
                co = pts3[i] + r * (math.cos(th) * N[i] + math.sin(th) * B[i])
                ring.append(bm.verts.new(Vector(co)))
                v_u.append(u)
            rings.append(ring)
        for i in range(m - 1):
            r0, r1 = rings[i], rings[i + 1]
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    # 12 organic branching crimson tendrils from jejunum/ileum coils -> mesenteric root -> climbing toward heart/chest
    rng = np.random.default_rng(77)
    n_si = len(si_pts)
    for k in range(12):
        idx = int((0.12 + 0.80 * (k / 11.0)) * (n_si - 1))
        p_start = si_pts[idx].copy()
        p_root = np.array([aorta_x + rng.uniform(-0.016, 0.016),
                           aorta_y + rng.uniform(-0.008, 0.006),
                           0.5 * (p_start[2] + p_mid[2]) + 0.035])
        p_chest = np.array([aorta_x + rng.uniform(-0.032, 0.032),
                            aorta_y - 0.015 + rng.uniform(-0.010, 0.008),
                            chest_top_z + rng.uniform(-0.025, 0.035)])
        # Add jagged bio-electric zig-zag micro-kinks along each filament
        raw = _catmull_rom_sample([p_start, 0.5*(p_start+p_root) + rng.uniform(-0.014, 0.014, 3),
                                   p_root, 0.5*(p_root+p_chest) + rng.uniform(-0.018, 0.018, 3),
                                   p_chest], n_pts=28)
        jitter = rng.uniform(-0.0045, 0.0045, raw.shape)
        jitter[0] = 0.0; jitter[-1] = 0.0
        _add_strand(raw + jitter, r_base=0.00145, n_seg=6)

    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name + '_Mesh')
    bm.to_mesh(me); bm.free()
    a_u = me.attributes.new('surge_u', 'FLOAT', 'POINT')
    a_u.data.foreach_set('value', np.array(v_u, dtype=np.float32))

    # Glowing crimson-scarlet electric pulse shader: invisible when SurgeIntensity==0,
    # fires ascending bright crimson electric arcs racing UP toward the chest when active!
    mat = bpy.data.materials.get(name + '_Mat') or bpy.data.materials.new(name + '_Mat')
    mat.use_nodes = True
    nt = mat.node_tree; Nn, Ln = nt.nodes, nt.links.new; Nn.clear()
    out = Nn.new('ShaderNodeOutputMaterial')
    tr = Nn.new('ShaderNodeBsdfTransparent'); tr.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    em = Nn.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (1.0, 0.015, 0.025, 1.0)

    clk = Nn.new('ShaderNodeGroup')
    clk.node_tree = bpy.data.node_groups.get('GULP_Absorption_Surge_Clock') or _get_or_create_surge_clock()
    att_u = Nn.new('ShaderNodeAttribute'); att_u.attribute_name = 'surge_u'
    tc = Nn.new('ShaderNodeTexCoord')

    # Ascending pulse wave along filament (`sin(14*u - 2.2*SurgePhase)^4`) * flickering 4D spark noise
    wu = Nn.new('ShaderNodeMath'); wu.operation = 'MULTIPLY'
    Ln(att_u.outputs['Fac'], wu.inputs[0]); wu.inputs[1].default_value = 11.0
    wp = Nn.new('ShaderNodeMath'); wp.operation = 'MULTIPLY'
    Ln(clk.outputs['SurgePhase'], wp.inputs[0]); wp.inputs[1].default_value = 3.2
    wsub = Nn.new('ShaderNodeMath'); wsub.operation = 'SUBTRACT'
    Ln(wu.outputs['Value'], wsub.inputs[0]); Ln(wp.outputs['Value'], wsub.inputs[1])
    wsin = Nn.new('ShaderNodeMath'); wsin.operation = 'SINE'; Ln(wsub.outputs['Value'], wsin.inputs[0])
    wpos = Nn.new('ShaderNodeMath'); wpos.operation = 'MAXIMUM'; Ln(wsin.outputs['Value'], wpos.inputs[0]); wpos.inputs[1].default_value = 0.0
    wsharp = Nn.new('ShaderNodeMath'); wsharp.operation = 'POWER'; Ln(wpos.outputs['Value'], wsharp.inputs[0]); wsharp.inputs[1].default_value = 2.6

    nz = Nn.new('ShaderNodeTexNoise'); nz.noise_dimensions = '4D'
    nz.inputs['Scale'].default_value = 38.0; nz.inputs['Detail'].default_value = 4.0
    Ln(tc.outputs['Object'], nz.inputs['Vector']); Ln(clk.outputs['SurgePhase'], nz.inputs['W'])
    n_mr = Nn.new('ShaderNodeMapRange')
    n_mr.inputs['From Min'].default_value = 0.36; n_mr.inputs['From Max'].default_value = 0.72
    n_mr.inputs['To Min'].default_value = 0.15; n_mr.inputs['To Max'].default_value = 1.0
    Ln(nz.outputs['Fac'], n_mr.inputs['Value'])

    vis_raw = Nn.new('ShaderNodeMath'); vis_raw.operation = 'MULTIPLY'
    Ln(wsharp.outputs['Value'], vis_raw.inputs[0]); Ln(n_mr.outputs['Result'], vis_raw.inputs[1])
    vis_tot = Nn.new('ShaderNodeMath'); vis_tot.operation = 'MULTIPLY'
    Ln(vis_raw.outputs['Value'], vis_tot.inputs[0]); Ln(clk.outputs['SurgeIntensity'], vis_tot.inputs[1])
    vis_cl = Nn.new('ShaderNodeClamp'); Ln(vis_tot.outputs['Value'], vis_cl.inputs['Value'])

    # Bright electric emission (up to 18.0 for crisp crimson halo!)
    em_s = Nn.new('ShaderNodeMath'); em_s.operation = 'MULTIPLY'
    Ln(vis_tot.outputs['Value'], em_s.inputs[0]); em_s.inputs[1].default_value = 18.0
    Ln(em_s.outputs['Value'], em.inputs['Strength'])

    # Shadow rays pass transparently so filaments cast ZERO dark shadows on internal organs!
    lp = Nn.new('ShaderNodeLightPath')
    inv_sh = Nn.new('ShaderNodeMath'); inv_sh.operation = 'SUBTRACT'
    inv_sh.inputs[0].default_value = 1.0; Ln(lp.outputs['Is Shadow Ray'], inv_sh.inputs[1])
    fac_cam = Nn.new('ShaderNodeMath'); fac_cam.operation = 'MULTIPLY'
    Ln(vis_cl.outputs['Result'], fac_cam.inputs[0]); Ln(inv_sh.outputs['Value'], fac_cam.inputs[1])

    mx = Nn.new('ShaderNodeMixShader')
    Ln(fac_cam.outputs['Value'], mx.inputs['Fac'])
    Ln(tr.outputs['BSDF'], mx.inputs[1]); Ln(em.outputs['Emission'], mx.inputs[2])
    Ln(mx.outputs['Shader'], out.inputs['Surface'])

    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    obj = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def build_full_lower_tract(pylorus_pt=(0.012, -0.011, 1.073), width_x=0.140, depth_y=0.044,
                           height_z=0.145, rig=None, power_absorbed=False, collection=None):
    """Build the complete anatomical lower GI tract in one call:
      1. Anatomical small intestine (C-duodenum -> asymmetric jejunum/ileum -> lower-right ileocecal valve)
      2. Anatomical large intestine (cecum -> ascending -> transverse -> descending -> sigmoid -> rectum)
         with 3-band taenia coli & rhythmic haustra
      3. Deformable chyme bolus mesh transitioning from liquid amber -> viscous paste -> firm solid while
         shrinking 80-90% in volume
      4. With : red bio-electric surge filaments climbing from coils toward the chest!
      5. Automatic multi-bone spine skinning (`skin_organ_to_spine`) if `rig` is provided!"""
    clk = _get_or_create_surge_clock()
    si_h = build_coiled_intestine(
        start_pt=pylorus_pt, width_x=width_x, depth_y=depth_y, height_z=height_z,
        lumen_radius=0.0132, wall_thickness=0.0028, n_rings=220, n_seg=26,
        anatomical=True, power_absorbed=power_absorbed, collection=collection,
    )
    attach_pyloric_and_motility(si_h, plicae_depth=0.0022, plicae_freq=70.0, seg_freq=18.0)

    li_h = build_large_intestine(
        ileocecal_pt=si_h['ileocecal_pt'], top_z=float(pylorus_pt[2]) - 0.006,
        width_x=width_x * 1.34, depth_y=depth_y * 1.05,
        lumen_radius=0.020, wall_thickness=0.0032, n_rings=190, n_seg=28,
        collection=collection,
    )
    attach_colon_haustra_motility(li_h, n_haustra=20.0, haustra_depth=0.16, taenia_pinch=0.11)

    # Deformable chyme bolus proxy whose volume shrinks 80-90% & shader solidifies along the tract!
    # Sized to `0.0092 m` base radius (~18.4 mm dia) so it travels 100% inside the 26 mm small-intestine lumen!
    old_b = bpy.data.objects.get('GULP_Chyme_Bolus')
    if old_b is not None:
        bpy.data.objects.remove(old_b, do_unlink=True)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.0092)
    bolus = bpy.context.active_object; bolus.name = 'GULP_Chyme_Bolus'
    bolus.rotation_mode = 'QUATERNION'
    for p in bolus.data.polygons: p.use_smooth = True
    bolus.data.materials.append(_make_chyme_material())

    filaments = _build_surge_filaments(
        si_h['centerline_rest'], chest_top_z=float(pylorus_pt[2]) + 0.24, collection=collection
    ) if power_absorbed else None

    if rig is not None:
        skin_organ_to_spine(si_h['organ'], rig, sigma_m=0.075)
        skin_organ_to_spine(li_h['organ'], rig, sigma_m=0.080)
        if filaments is not None:
            skin_organ_to_spine(filaments, rig, sigma_m=0.085)

    return {
        'small': si_h,
        'large': li_h,
        'bolus': bolus,
        'filaments': filaments,
        'surge_clock': clk,
        'pylorus_z': float(pylorus_pt[2]),
        'height_z': float(height_z),
    }


def set_absorption_surge(tract_h, u_total, time_s=0.0, surge_gain=1.0, belly_handle=None):
    """Evaluate & apply the unified lower-tract transit, 80-90% absorption volume drop,
    liquid->paste->solid chyme transition, and red bio-electric power surge at `u_total in [0, 1]`!"""
    vol_frac, solid_fac, surge_env, is_colon, s_loc = absorption_profile(u_total)
    si_h, li_h = tract_h['small'], tract_h['large']

    # Segmentation kneading phase & contraction-synced surge beat!
    seg_ph = 2.0 * math.pi * 0.85 * float(time_s)
    beat = 0.58 + 0.42 * (math.sin(seg_ph) ** 2)
    surge_int = float(surge_gain) * surge_env * beat

    # Radius scales strictly with volume^(1/3) so 89% volume absorption visibly shrinks the lump & stretch!
    rad_scale = max(0.32, vol_frac ** (1.0 / 3.0))
    pyl_open = math.exp(-((u_total - 0.05) / 0.05) ** 2) + 0.18 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 0.5 * time_s))

    if not is_colon:
        set_motility(si_h, pyloric_open=pyl_open, seg_phase=seg_ph, seg_amp=0.30,
                     peri_pos=s_loc, peri_amp=0.48, bolus_s=s_loc,
                     bolus_stretch=0.92 * rad_scale, belly_handle=belly_handle)
        cmod, csocks = li_h['haustra_mod'], li_h['haustra_socks']
        cmod[csocks['HaustraPhase']] = 2.0 * math.pi * 0.25 * float(time_s)
        cmod[csocks['MassPos']] = -0.25; cmod[csocks['MassStretch']] = 0.0
        li_h['organ'].update_tag()
        pw, tw = eval_centerline(si_h, s_loc)
        surge_s = s_loc
    else:
        set_motility(si_h, pyloric_open=0.14, seg_phase=seg_ph, seg_amp=0.18,
                     peri_pos=1.2, peri_amp=0.0, bolus_s=1.2, bolus_stretch=0.0, belly_handle=None)
        cmod, csocks = li_h['haustra_mod'], li_h['haustra_socks']
        cmod[csocks['HaustraPhase']] = 2.0 * math.pi * 0.28 * float(time_s)
        cmod[csocks['MassPos']] = s_loc
        cmod[csocks['MassStretch']] = 0.48 * rad_scale
        li_h['organ'].update_tag()
        pw, tw = eval_centerline(li_h, s_loc)
        if belly_handle is not None:
            bmod, bsocks = belly_handle['mod'], belly_handle['socks']
            bmod[bsocks['BulgePos']] = (float(pw[0]), float(pw[1]), float(pw[2]))
            bmod[bsocks['BulgeAmp']] = float(belly_handle['peak_m'] * 0.45 * rad_scale * math.sin(math.pi * max(0.0, min(1.0, s_loc))))
            belly_handle['body'].update_tag()
        surge_s = 0.96

    # Position, align long axis along tube tangent `tw`, & shrink deformable chyme bolus strictly inside lumen!
    # Also gently compress transverse radius through the narrow pyloric sphincter entry (`u < 0.07`)!
    bol = tract_h['bolus']
    bol.location = Vector(pw)
    bol.rotation_mode = 'QUATERNION'
    tv = Vector((float(tw[0]), float(tw[1]), float(tw[2])))
    if tv.length > 1e-6:
        bol.rotation_quaternion = tv.normalized().to_track_quat('Z', 'Y')
    pyl_fit = 0.56 + 0.44 * min(1.0, max(0.0, float(u_total)) / 0.08)
    r_tr = rad_scale * pyl_fit
    bol.scale = Vector((r_tr, r_tr, rad_scale * (1.14 - 0.26 * solid_fac)))

    # Update shared shader clock driving mucosal electric crackles, ascending filaments, chyme solidification,
    # and external sleeping-skin subsurface surge!
    clk = tract_h['surge_clock']
    z_climb = (tract_h['pylorus_z'] - 0.5 * tract_h['height_z']) + 0.30 * ((0.5 * time_s) % 1.0)
    for k, val in (('SurgeS', surge_s), ('SurgeIntensity', surge_int), ('SurgePhase', 2.4 * float(time_s)),
                   ('SurgeClimbZ', z_climb), ('SolidFac', solid_fac)):
        vn = clk.nodes.get(k + '_Val')
        if vn is not None:
            vn.outputs[0].default_value = float(val)

    return dict(vol_frac=vol_frac, solid_fac=solid_fac, surge_intensity=surge_int, is_colon=is_colon, pos_w=pw)


def couple_external_surge_glow(body_mesh, center_w=(0.0, -0.06, 1.04), peak_emission=0.45,
                               anchor_obj=None, material_names=None):
    """Add a subtle deep-crimson bioluminescent subsurface energy pulse bleeding faintly through
    the character's resting torso skin (e.g. a sleeping character absorbing powers),
    driven live by `GULP_Absorption_Surge_Clock`!

    Pass `anchor_obj` (an empty oriented in the character's local upright torso frame, e.g.
    `+Z` toward head, `-Y` toward anterior belly) so the glow works seamlessly in ANY pose
    (standing, sitting, or lying supine in bed!)."""
    clk = bpy.data.node_groups.get('GULP_Absorption_Surge_Clock') or _get_or_create_surge_clock()
    done = {}
    for i_m, m in enumerate(body_mesh.data.materials):
        if m is None: continue
        if material_names is not None and m.name not in material_names:
            continue
        if m.name not in done:
            dm = m.copy(); dm.name = 'SURGE_SKIN_' + m.name; dm.use_nodes = True
            nt = dm.node_tree; Nn, Ln = nt.nodes, nt.links.new
            bsdf = next((n for n in Nn if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf is None:
                done[m.name] = dm; continue
            cg = Nn.new('ShaderNodeGroup'); cg.node_tree = clk
            if anchor_obj is not None:
                tc_a = Nn.new('ShaderNodeTexCoord'); tc_a.object = anchor_obj
                pos_sock = tc_a.outputs['Object']
            else:
                geom = Nn.new('ShaderNodeNewGeometry')
                pos_sock = geom.outputs['Position']
            sep = Nn.new('ShaderNodeSeparateXYZ'); Ln(pos_sock, sep.inputs['Vector'])

            # Soft glowing band climbing upward across anterior belly -> sternum
            dx = Nn.new('ShaderNodeMath'); dx.operation = 'DIVIDE'
            Ln(sep.outputs['X'], dx.inputs[0]); dx.inputs[1].default_value = 0.115
            dz_sub = Nn.new('ShaderNodeMath'); dz_sub.operation = 'SUBTRACT'
            Ln(sep.outputs['Z'], dz_sub.inputs[0]); Ln(cg.outputs['SurgeClimbZ'], dz_sub.inputs[1])
            dz = Nn.new('ShaderNodeMath'); dz.operation = 'DIVIDE'
            Ln(dz_sub.outputs['Value'], dz.inputs[0]); dz.inputs[1].default_value = 0.115
            r2 = Nn.new('ShaderNodeMath'); r2.operation = 'ADD'
            dx2 = Nn.new('ShaderNodeMath'); dx2.operation = 'POWER'; Ln(dx.outputs['Value'], dx2.inputs[0]); dx2.inputs[1].default_value = 2.0
            dz2 = Nn.new('ShaderNodeMath'); dz2.operation = 'POWER'; Ln(dz.outputs['Value'], dz2.inputs[0]); dz2.inputs[1].default_value = 2.0
            Ln(dx2.outputs['Value'], r2.inputs[0]); Ln(dz2.outputs['Value'], r2.inputs[1])
            g_arg = Nn.new('ShaderNodeMath'); g_arg.operation = 'MULTIPLY'; g_arg.inputs[0].default_value = -0.5; Ln(r2.outputs['Value'], g_arg.inputs[1])
            g_rad = Nn.new('ShaderNodeMath'); g_rad.operation = 'EXPONENT'; Ln(g_arg.outputs['Value'], g_rad.inputs[0])

            # Gate to anterior torso (`Y < 0.02` in upright or anchor frame!) & delicate vascular flicker noise
            fy = Nn.new('ShaderNodeMapRange'); fy.interpolation_type = 'SMOOTHSTEP'
            fy.inputs['From Min'].default_value = 0.03; fy.inputs['From Max'].default_value = -0.04
            fy.inputs['To Min'].default_value = 0.0; fy.inputs['To Max'].default_value = 1.0
            Ln(sep.outputs['Y'], fy.inputs['Value'])

            # Organic noise-warped branching venous arcs + soft deep crimson subsurface glow (zero geometric tiles!)
            nz_warp = Nn.new('ShaderNodeTexNoise'); nz_warp.inputs['Scale'].default_value = 22.0; nz_warp.inputs['Detail'].default_value = 5.0
            Ln(pos_sock, nz_warp.inputs['Vector'])
            w_pos = Nn.new('ShaderNodeMix'); w_pos.data_type = 'VECTOR'; w_pos.inputs['Factor'].default_value = 0.045
            Ln(pos_sock, w_pos.inputs['A']); Ln(nz_warp.outputs['Color'], w_pos.inputs['B'])
            nz = Nn.new('ShaderNodeTexVoronoi'); nz.feature = 'DISTANCE_TO_EDGE'; nz.inputs['Scale'].default_value = 34.0
            Ln(w_pos.outputs['Result'], nz.inputs['Vector'])
            vr = Nn.new('ShaderNodeMapRange'); vr.inputs['From Min'].default_value = 0.0; vr.inputs['From Max'].default_value = 0.055
            vr.inputs['To Min'].default_value = 2.6; vr.inputs['To Max'].default_value = 0.45
            Ln(nz.outputs['Distance'], vr.inputs['Value'])

            m1 = Nn.new('ShaderNodeMath'); m1.operation = 'MULTIPLY'; Ln(g_rad.outputs['Value'], m1.inputs[0]); Ln(fy.outputs['Result'], m1.inputs[1])
            m2 = Nn.new('ShaderNodeMath'); m2.operation = 'MULTIPLY'; Ln(m1.outputs['Value'], m2.inputs[0]); Ln(vr.outputs['Result'], m2.inputs[1])
            m3 = Nn.new('ShaderNodeMath'); m3.operation = 'MULTIPLY'; Ln(m2.outputs['Value'], m3.inputs[0]); Ln(cg.outputs['SurgeIntensity'], m3.inputs[1])
            m4 = Nn.new('ShaderNodeMath'); m4.operation = 'MULTIPLY'; Ln(m3.outputs['Value'], m4.inputs[0]); m4.inputs[1].default_value = float(peak_emission)

            bsdf.inputs['Emission Color'].default_value = (1.0, 0.015, 0.025, 1.0)
            Ln(m4.outputs['Value'], bsdf.inputs['Emission Strength'])
            done[m.name] = dm
        body_mesh.data.materials[i_m] = done[m.name]
    print(f'[gulp_intestine] Coupled external crimson subsurface surge glow onto {body_mesh.name} (peak={peak_emission}, anchor={anchor_obj.name if anchor_obj else None})', flush=True)


# ---------------------------------------------------------------------------
# 7. LONGITUDINAL CROSS-SECTION CUTAWAY (EXPOSING INNER PLICAE, HAUSTRA & CHYME!)
# ---------------------------------------------------------------------------
def add_longitudinal_cutaway(organ_obj, cut_dir=(0.0, -1.0, 0.0), threshold=0.04,
                             prefix='XSEC'):
    """Slice open the front camera-facing half of a small or large intestine mesh along its exact
    longitudinal centerline using its parametric outward radial normal (`int_rad`), exposing the
    full hollow double-walled channel, inner `plicae circulares` / colonic haustra, crimson
    mucosal absorption crackles, and internal chyme bolus while casting zero front-half shadows!"""
    cd = Vector(cut_dir).normalized()
    done = {}
    for i_m, m in enumerate(organ_obj.data.materials):
        if m is None:
            continue
        if m.name not in done:
            nm = f'{prefix}_{m.name}'
            if nm in bpy.data.materials:
                bpy.data.materials.remove(bpy.data.materials[nm])
            dm = m.copy(); dm.name = nm; dm.use_nodes = True
            nt = dm.node_tree; Nn, Ln = nt.nodes, nt.links.new
            out = next((n for n in Nn if n.type == 'OUTPUT_MATERIAL'), None)
            if out is None or not out.inputs['Surface'].is_linked:
                done[m.name] = dm; continue
            orig_sock = out.inputs['Surface'].links[0].from_socket
            for lk in list(out.inputs['Surface'].links):
                nt.links.remove(lk)

            # Project per-vertex outward radial vector `int_rad` onto `cut_dir`:
            # front half (`dot > threshold`) becomes cleanly transparent; back half stays 100% solid!
            att_rad = Nn.new('ShaderNodeAttribute'); att_rad.attribute_name = 'int_rad'
            dp = Nn.new('ShaderNodeVectorMath'); dp.operation = 'DOT_PRODUCT'
            Ln(att_rad.outputs['Vector'], dp.inputs[0])
            dp.inputs[1].default_value = (float(cd.x), float(cd.y), float(cd.z))

            # Crisp surgical cutaway transition across 0.04 band
            cut_mr = Nn.new('ShaderNodeMapRange'); cut_mr.interpolation_type = 'SMOOTHSTEP'
            cut_mr.inputs['From Min'].default_value = float(threshold) - 0.02
            cut_mr.inputs['From Max'].default_value = float(threshold) + 0.04
            cut_mr.inputs['To Min'].default_value = 0.0
            cut_mr.inputs['To Max'].default_value = 1.0
            Ln(dp.outputs['Value'], cut_mr.inputs['Value'])

            # Let shadow rays pass cleanly through the cut front half so inner plicae & chyme are richly lit!
            tr = Nn.new('ShaderNodeBsdfTransparent'); tr.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
            mx = Nn.new('ShaderNodeMixShader')
            Ln(cut_mr.outputs['Result'], mx.inputs['Fac'])
            Ln(orig_sock, mx.inputs[1]); Ln(tr.outputs['BSDF'], mx.inputs[2])
            Ln(mx.outputs['Shader'], out.inputs['Surface'])
            done[m.name] = dm
        organ_obj.data.materials[i_m] = done[m.name]
    print(f'[gulp_intestine] Applied longitudinal cross-section cutaway on {organ_obj.name} (dir={tuple(round(x,2) for x in cd)})', flush=True)
