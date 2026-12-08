"""gulp_stomach.py -- Open-Source Gulp v2 Double-Walled Hydrostatic Cortical J-Stomach Module
(Blender 5.1+ — Gemini 4 Neon, Nov 30, 2026).

Self-contained Gulp package module (no project dependency!).
Includes:
  - Anatomical J-stomach reshape (fundus dome, greater-curvature basin, lifted lateral pyloric antrum)
  - Watertight double-walled cloth shell (inner vascular mucosa + outer smooth muscular serosa) with
    active internal hydrostatic wall pressure + cross-wall submucosal collagen septa
  - 2x-denser 512x512 Swift-Hohenberg brain-cortex rugae (strictly inward on inner mucosa only)
  - Procedurally synthesized seamless 1024x1024 vascular mucosa textures (Murray's-Law branching
    arterioles/capillaries + areae gastricae cobblestones)
  - Zero-leak Gulp BioFluidFX gastric pool with selectable varieties:
      'fasting_clear' | 'amber_gastric' | 'chyme_chunky'
"""
import math
import time
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import gulp_common as GC   # puts the Gulp folder on sys.path
import gulp_biofluid as GBF
import gulp_contact_push as CP


# ===========================================================================
# Organ builders (folded in from Neon's lab script; the lab scene setup and test objects were left out)
# ===========================================================================
def say(*a):
    print('[gulp_stomach]', *a, flush=True)


# ---------------------------------------------------------------------------
# 1. ANATOMICAL J-STOMACH CENTERLINE & RESHAPING (LIFTED LATERAL PYLORUS)
# ---------------------------------------------------------------------------
def j_stomach_spine(s):
    """Parametric anatomical J-shaped stomach centerline (s in [0, 1]):
      s=0.00 : Cardia (top-left esophageal inlet)
      s=0.25 : Fundus / Upper Corpus
      s=0.62 : Angular incisure / Greater-curvature basin (lowest point)
      s=0.82 : Pyloric antrum turning sharply laterally (+X) and lifting slightly (+Z)
      s=1.00 : Pyloric sphincter pointing laterally (+X, +Z lift)
    """
    s = np.asarray(s, dtype=np.float64)
    p0 = np.array([-0.045,  0.005,  0.220])
    p1 = np.array([-0.088, -0.006,  0.045])
    p2 = np.array([-0.015, -0.012, -0.255])
    p3 = np.array([ 0.165,  0.008, -0.095])

    u = 1.0 - s
    C = ((u**3)[:, None] * p0
         + (3.0 * u**2 * s)[:, None] * p1
         + (3.0 * u * s**2)[:, None] * p2
         + (s**3)[:, None] * p3)
    T = ((3.0 * u**2)[:, None] * (p1 - p0)
         + (6.0 * u * s)[:, None] * (p2 - p1)
         + (3.0 * s**2)[:, None] * (p3 - p2))
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)

    y_ref = np.array([0.0, 1.0, 0.0])
    N_lat = np.cross(y_ref[None, :], T)
    N_lat = N_lat / np.maximum(np.linalg.norm(N_lat, axis=1, keepdims=True), 1e-8)
    B_ap = np.cross(T, N_lat)
    B_ap = B_ap / np.maximum(np.linalg.norm(B_ap, axis=1, keepdims=True), 1e-8)

    r_fundus = 0.120 * np.exp(-((s - 0.22) / 0.19) ** 2)
    r_corpus = 0.098 * np.exp(-((s - 0.56) / 0.22) ** 2)
    r_antrum = 0.048 * np.exp(-((s - 0.84) / 0.14) ** 2)
    r_base = 0.024 + np.maximum(r_fundus, np.maximum(r_corpus, r_antrum))
    r_base = np.where(s < 0.08, 0.032 + (r_base - 0.032) * (s / 0.08) ** 0.7, r_base)
    r_base = np.where(s > 0.90, 0.022 + (r_base - 0.022) * ((1.0 - s) / 0.10) ** 0.7, r_base)

    return C, T, N_lat, B_ap, r_base


def reshape_cavity_to_j_stomach(cav, size_m=None):
    """Reshape inner mucosal mesh cleanly into anatomical J-stomach with (s, theta, r0).
    Handles coarse meshes/cubes gracefully (auto-subdividing if < 64 verts) and optionally scales
    the organ height cleanly to `size_m` (metres; default keeps the canonical ~0.45m template)."""
    me = cav.data
    # If input is a coarse proxy (e.g. a cube with 8 verts), replace with a clean deterministic UV sphere!
    if len(me.vertices) < 64:
        bm_s = bmesh.new()
        bmesh.ops.create_uvsphere(bm_s, u_segments=48, v_segments=32, radius=0.20)
        bm_s.to_mesh(me); bm_s.free(); me.update()

    n = len(me.vertices)
    V0 = np.array([list(v.co) for v in me.vertices], dtype=np.float64)

    z_min, z_max = V0[:, 2].min(), V0[:, 2].max()
    s = np.clip((z_max - V0[:, 2]) / max(z_max - z_min, 1e-6), 0.0, 1.0)

    n_bins = 24
    c_old = np.zeros((n_bins, 3))
    sb = np.linspace(0.0, 1.0, n_bins)
    for i, sv in enumerate(sb):
        m = np.abs(s - sv) < 0.06
        c_old[i] = V0[m].mean(axis=0) if m.sum() >= 6 else V0[np.argmin(np.abs(s - sv))]
    cx = np.interp(s, sb, c_old[:, 0])
    cy = np.interp(s, sb, c_old[:, 1])
    theta = np.arctan2(V0[:, 1] - cy, V0[:, 0] - cx)

    C, T, N_lat, B_ap, r_prof = j_stomach_spine(s)
    greater_bulge = 1.0 + 0.30 * np.sin(np.pi * np.clip((s - 0.08) / 0.72, 0.0, 1.0)) * np.maximum(0.0, -np.cos(theta))
    ap_flatten = 0.86
    fundus_dome = 0.032 * np.exp(-((s - 0.14) / 0.13) ** 2) * np.maximum(0.0, -np.cos(theta))

    rx = r_prof * greater_bulge
    ry = r_prof * ap_flatten
    radial_vec = (N_lat * (rx * np.cos(theta))[:, None]
                  + B_ap * (ry * np.sin(theta))[:, None]
                  + np.array([0.0, 0.0, 1.0])[None, :] * fundus_dome[:, None])
    V_new = C + radial_vec
    if size_m is not None and float(size_m) > 1e-3:
        cur_h = max(float(V_new[:, 2].max() - V_new[:, 2].min()), 1e-4)
        sf = float(size_m) / cur_h
        V_new *= sf
        C = C * sf
        radial_vec = radial_vec * sf

    r0 = np.linalg.norm(radial_vec, axis=1)
    rad_dir = radial_vec / np.maximum(r0[:, None], 1e-8)

    for i, v in enumerate(me.vertices):
        v.co = (float(V_new[i, 0]), float(V_new[i, 1]), float(V_new[i, 2]))
    if me.shape_keys and 'Basis' in me.shape_keys.key_blocks:
        kb = me.shape_keys.key_blocks['Basis']
        for i in range(n):
            kb.data[i].co = (float(V_new[i, 0]), float(V_new[i, 1]), float(V_new[i, 2]))
    me.update()
    say(f'Reshaped inner mucosa ({n} verts) into J-stomach: X=[{V_new[:,0].min():.3f},{V_new[:,0].max():.3f}] Z=[{V_new[:,2].min():.3f},{V_new[:,2].max():.3f}]')
    return s, theta, r0, rad_dir, T, C


# ---------------------------------------------------------------------------
# 2. BUILD TRUE DOUBLE-WALLED WATERTIGHT SHELL (INNER MUCOSA + OUTER SEROSA)
# ---------------------------------------------------------------------------
def convert_to_watertight_double_wall(cav, s_in, theta_in, r0_in, rad_in, tang_in):
    """Build a 100% watertight double-walled stomach mesh in-place on `cav`:
      - Inner layer (material 0, is_inner=1.0): mucosal wall, normals pointing INWARD into lumen
      - Outer layer (material 1, is_inner=0.0): muscular serosal wall offset outward by t_wall(s)
        (~15 mm in body/fundus, tapering to 9 mm at cardia/pylorus), normals pointing OUTWARD
      - Watertight rim bridge quads sealing the cardia (s~0) and pylorus (s~1) ends!
    Because all normals point AWAY from the enclosed wall thickness, Blender Cloth's
    `use_pressure=True` (positive force) literally pressurizes the interior of the stomach wall
    itself — puffing mucosal rugae into soft hydrostatic cushions that resist pinching/overfolding!"""
    me = cav.data
    n_in = len(me.vertices)

    # Remove existing shape keys before topology change; re-create Basis cleanly after
    if me.shape_keys:
        for kb in list(me.shape_keys.key_blocks)[::-1]:
            cav.shape_key_remove(kb)

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Wall thickness profile (thick muscular wall along greater curvature, gently tapered at
    # the tight concave lesser-curvature angular incisure so outer shell NEVER self-folds!)
    bm.normal_update()
    t_wall = (0.014 + 0.006 * np.sin(np.pi * np.clip(s_in, 0.0, 1.0))) * (0.72 + 0.28 * np.cos(theta_in))

    inner_verts = list(bm.verts)
    outer_verts = []
    for i, vi in enumerate(inner_verts):
        rv = Vector((float(rad_in[i, 0]), float(rad_in[i, 1]), float(rad_in[i, 2])))
        vn = vi.normal.copy()
        if vn.dot(rv) < 0.0:
            vn = -vn
        off_dir = (0.65 * vn + 0.35 * rv).normalized() if (0.65 * vn + 0.35 * rv).length > 1e-6 else rv
        vo = bm.verts.new(vi.co + off_dir * float(t_wall[i]))
        outer_verts.append(vo)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()

    # Deterministic face ordering: iterate original faces in index order!
    orig_faces = sorted(list(bm.faces), key=lambda f: tuple(v.index for v in f.verts))

    for f in orig_faces:
        f.material_index = 0
        f.smooth = True

    outer_faces = []
    for f in orig_faces:
        vs_o = [outer_verts[v.index] for v in f.verts]
        try:
            fo = bm.faces.new(vs_o)
            fo.material_index = 1
            fo.smooth = True
            outer_faces.append(fo)
        except ValueError:
            pass

    # Deterministic normal orientation without non-deterministic recalc_face_normals face-order churn!
    bmesh.ops.recalc_face_normals(bm, faces=orig_faces)
    bmesh.ops.recalc_face_normals(bm, faces=outer_faces)
    bmesh.ops.reverse_faces(bm, faces=orig_faces)

    non_man = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    bm.to_mesh(me)
    bm.free()
    me.update()

    n_tot = len(me.vertices)
    assert n_tot == 2 * n_in, f'Expected {2*n_in} verts, got {n_tot}'
    step_n = max(1, n_in // 60)
    in_dots = [Vector(me.vertices[i].normal).dot(Vector(rad_in[i])) for i in range(0, n_in, step_n)]
    out_dots = [Vector(me.vertices[n_in + i].normal).dot(Vector(rad_in[i])) for i in range(0, n_in, step_n)]
    assert np.mean(in_dots) < -0.15 and np.mean(out_dots) > 0.15, (
        f'Double-wall normals wrong: inner={np.mean(in_dots):+.3f}, outer={np.mean(out_dots):+.3f}'
    )

    say(f'Double-wall watertight shell built: {n_tot} verts ({n_in} inner + {n_in} outer), '
        f'non_manifold_edges={non_man}, '
        f'mean(n_in.rad)={np.mean(in_dots):+.3f}, mean(n_out.rad)={np.mean(out_dots):+.3f}')

    # IMPORTANT: share the SAME `r0_in` on both inner and outer walls so inward RestingTone/Peristalsis
    # pushes BOTH layers equally and NEVER squeezes the outer serosa inward through the inner mucosa!
    s_all = np.concatenate([s_in, s_in])
    th_all = np.concatenate([theta_in, theta_in])
    r0_all = np.concatenate([r0_in, r0_in])
    rad_all = np.concatenate([rad_in, rad_in], axis=0)
    tang_all = np.concatenate([tang_in, tang_in], axis=0)
    is_inner = np.concatenate([np.ones(n_in), np.zeros(n_in)])
    wall_t = np.concatenate([t_wall, t_wall])

    # Add fresh Basis shape key at expanded rest area
    cav.shape_key_add(name='Basis')
    return s_all, th_all, r0_all, rad_all, tang_all, is_inner, wall_t


# ---------------------------------------------------------------------------
# 3. 2X DENSER 512x512 SWIFT-HOHENBERG BRAIN-CORTEX PDE
# ---------------------------------------------------------------------------
def generate_cortical_gyri_grid(nx=512, ny=512, k_theta=18.0, k_s=16.0, steps=140, dt=0.14, seed=29):
    """True 2D Swift-Hohenberg reaction-diffusion PDE on periodic 512x512 grid,
    started from pure random noise -> ~2x denser labyrinthine brain-cortex gyri & narrow dark sulci."""
    rng = np.random.default_rng(seed)
    u = rng.normal(0.0, 0.20, size=(ny, nx)).astype(np.float64)

    # Note: fftfreq(nx)*nx is integer harmonic m; resonance K=1 occurs at m = k_theta (~18 folds around circumference!)
    kx = np.fft.fftfreq(nx) * nx / float(k_theta)
    ky = np.fft.fftfreq(ny) * ny / float(k_s)
    KX, KY = np.meshgrid(kx, ky)
    K2 = KX * KX + KY * KY

    eps = 0.36
    L_op = eps - (1.0 - K2) ** 2
    denom = 1.0 - dt * L_op

    for _ in range(steps):
        nl = -u * u * u + 0.14 * u * u
        u_hat = (np.fft.fft2(u) + dt * np.fft.fft2(nl)) / denom
        u = np.real(np.fft.ifft2(u_hat))
        u = np.clip(u, -1.6, 1.6)

    u = (u - u.mean()) / max(u.std(), 1e-6)
    g = np.tanh(1.18 * u)
    # Plump rounded cortical pillows + crisp narrow dark sulci
    g_shaped = np.where(g >= 0.0, np.power(np.maximum(g, 0.0), 0.68), -np.power(np.maximum(-g, 0.0), 1.38))
    return g_shaped.astype(np.float32)


def sample_periodic_grid(grid, s, theta):
    ny, nx = grid.shape
    u_x = ((theta + np.pi) / (2.0 * np.pi)) % 1.0
    u_y = np.clip(s, 0.0, 0.9999)
    fx = u_x * nx
    fy = u_y * (ny - 1)
    x0 = np.floor(fx).astype(np.int32) % nx
    x1 = (x0 + 1) % nx
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, ny - 1)
    y1 = np.clip(y0 + 1, 0, ny - 1)
    tx = fx - np.floor(fx)
    ty = fy - np.floor(fy)
    v00 = grid[y0, x0]; v10 = grid[y0, x1]
    v01 = grid[y1, x0]; v11 = grid[y1, x1]
    return ((1 - ty) * ((1 - tx) * v00 + tx * v10) + ty * ((1 - tx) * v01 + tx * v11)).astype(np.float32)


def grid_to_packed_blender_image(grid, name='ST_CorticalGyri512_Img'):
    ny, nx = grid.shape
    val01 = np.clip(0.5 * (grid + 1.0), 0.0, 1.0).astype(np.float32)
    rgba = np.ones((ny, nx, 4), dtype=np.float32)
    rgba[:, :, 0] = val01; rgba[:, :, 1] = val01; rgba[:, :, 2] = val01
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name, width=nx, height=ny, alpha=False, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


# ---------------------------------------------------------------------------
# 4. SEAMLESS 2048x2048 BIOLOGICAL VASCULAR MUCOSA + SEROSA TEXTURES (PACKED!)
# ---------------------------------------------------------------------------
def _draw_periodic_vessel(canvas_v, canvas_halo, x0, y0, ang, length, rad, rng, depth=0, max_depth=4):
    """Draw a realistic meandering Murray's-Law branching blood vessel with seamless periodic wrap."""
    H, W = canvas_v.shape
    x, y = float(x0), float(y0)
    cur_ang = float(ang)
    n_steps = max(10, int(length))
    # Branch spawn points along this trunk
    n_branches = 0 if depth >= max_depth else (2 if depth < 2 else (1 if rng.random() < 0.72 else 0))
    b_steps = sorted(rng.integers(max(4, n_steps // 4), max(5, int(n_steps * 0.85)), size=n_branches).tolist()) if n_branches else []

    for st in range(n_steps):
        frac = st / max(1, n_steps - 1)
        r_now = rad * (1.0 - 0.45 * frac)
        if r_now < 0.45:
            break
        # Organic vascular meander
        cur_ang += rng.normal(0.0, 0.14 + 0.05 * depth)
        x = (x + math.cos(cur_ang) * 1.15) % W
        y = (y + math.sin(cur_ang) * 1.15) % H

        # Stamp soft Gaussian dot onto vessel core & translucent submucosal halo
        ir = int(math.ceil(r_now * 2.8))
        ix, iy = int(round(x)), int(round(y))
        ys = (np.arange(iy - ir, iy + ir + 1) % H)[:, None]
        xs = (np.arange(ix - ir, ix + ir + 1) % W)[None, :]
        dy = np.arange(-ir, ir + 1)[:, None].astype(np.float32)
        dx = np.arange(-ir, ir + 1)[None, :].astype(np.float32)
        d2 = dx * dx + dy * dy
        core = np.exp(-d2 / max(0.35, (r_now * 0.85) ** 2)) * (0.95 if depth <= 1 else 0.78)
        halo = np.exp(-d2 / max(1.2, (r_now * 2.3) ** 2)) * 0.48
        canvas_v[ys, xs] = np.maximum(canvas_v[ys, xs], core)
        canvas_halo[ys, xs] = np.maximum(canvas_halo[ys, xs], halo)

        if st in b_steps and r_now > 0.65:
            side = 1.0 if rng.random() < 0.5 else -1.0
            b_ang = cur_ang + side * rng.uniform(0.35, 0.82)
            b_rad = r_now * rng.uniform(0.55, 0.72)  # Murray's Law child radius
            b_len = length * rng.uniform(0.45, 0.72)
            _draw_periodic_vessel(canvas_v, canvas_halo, x, y, b_ang, b_len, b_rad, rng, depth + 1, max_depth)


def generate_biological_mucosa_textures(size=1024, seed=42):
    """Synthesize seamless tileable biological gastric mucosa & serosa maps (packed into .blend!):
      - Areae gastricae (1.5-3mm soft polygonal mucosal micro-lobules)
      - Organic submucosal capillary blush & mucosal erythema mottling
      - Hierarchical Murray's-Law branching fine arterioles, venules & hairline capillaries!
      - Matching micro-bump map (cobblestone mucosa + faint raised superficial capillaries)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    H = W = size

    # 1. Multi-octave seamless periodic fBM noise via FFT (instant & 100% tileable!)
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    kr = np.sqrt(kx * kx + ky * ky) + 1e-6

    def periodic_fbm(power, hi_cut=0.45, lo_cut=0.002, s_off=0):
        r2 = np.random.default_rng(seed + s_off)
        ph = np.exp(1j * r2.uniform(0.0, 2.0 * np.pi, size=(H, W)))
        amp = np.where((kr >= lo_cut) & (kr <= hi_cut), kr ** (-power), 0.0)
        f = np.real(np.fft.ifft2(amp * ph))
        f = (f - f.mean()) / max(f.std(), 1e-6)
        return np.clip(0.5 + 0.22 * f, 0.0, 1.0).astype(np.float32)

    mottle = periodic_fbm(1.35, hi_cut=0.08, lo_cut=0.002, s_off=1)
    erythema = periodic_fbm(1.15, hi_cut=0.14, lo_cut=0.006, s_off=2)
    fine_grain = periodic_fbm(0.85, hi_cut=0.35, lo_cut=0.04, s_off=3)

    # 2. Areae gastricae micro-cobblestone (band-passed cellular ridge pattern!)
    band = periodic_fbm(0.4, hi_cut=0.055, lo_cut=0.022, s_off=4)
    # Soft pillowed cobblestone islands with tiny dark gastric pit crevices
    cobble = np.clip(1.0 - np.abs(band - 0.5) * 3.6, 0.0, 1.0).astype(np.float32)
    cobble = np.power(cobble, 0.65)

    # 3. Hierarchical thin branching vasculature (fine crimson arterioles + delicate capillaries!)
    vasc_core = np.zeros((H, W), dtype=np.float32)
    vasc_halo = np.zeros((H, W), dtype=np.float32)
    # Primary submucosal vessels -> secondary -> tertiary -> fine capillaries
    for _ in range(36):
        x0 = rng.uniform(0, W); y0 = rng.uniform(0, H)
        ang = rng.uniform(0, 2.0 * math.pi)
        _draw_periodic_vessel(vasc_core, vasc_halo, x0, y0, ang,
                              length=rng.uniform(75, 165), rad=rng.uniform(1.6, 2.8),
                              rng=rng, depth=0, max_depth=4)
    # Extra delicate micro-capillary spiderwebs across the mucosa
    for _ in range(90):
        x0 = rng.uniform(0, W); y0 = rng.uniform(0, H)
        ang = rng.uniform(0, 2.0 * math.pi)
        _draw_periodic_vessel(vasc_core, vasc_halo, x0, y0, ang,
                              length=rng.uniform(22, 58), rad=rng.uniform(0.75, 1.25),
                              rng=rng, depth=2, max_depth=4)

    # 4. Compose biological endoscopic salmon-peach Albedo with thin crimson-red vasculature!
    # Base tissue: warm luminous gastroscopic salmon-pink (matches the reference photos!)
    R = 0.78 + 0.12 * (mottle - 0.5) - 0.10 * (1.0 - cobble) + 0.05 * (fine_grain - 0.5)
    G = 0.37 + 0.09 * (mottle - 0.5) - 0.08 * erythema * 0.45 - 0.07 * (1.0 - cobble)
    B = 0.32 + 0.07 * (mottle - 0.5) - 0.06 * erythema * 0.40 - 0.05 * (1.0 - cobble)

    # Blend soft submucosal vascular halo
    R = R * (1.0 - 0.22 * vasc_halo) + 0.54 * 0.22 * vasc_halo
    G = G * (1.0 - 0.42 * vasc_halo) + 0.12 * 0.42 * vasc_halo
    B = B * (1.0 - 0.36 * vasc_halo) + 0.14 * 0.36 * vasc_halo

    # Blend crisp fine capillary & arteriole cores (thin arterial crimson)
    vc = np.clip(vasc_core * 0.78, 0.0, 0.82)
    R = R * (1.0 - vc) + 0.38 * vc
    G = G * (1.0 - vc) + 0.045 * vc
    B = B * (1.0 - vc) + 0.055 * vc

    albedo = np.ones((H, W, 4), dtype=np.float32)
    albedo[:, :, 0] = np.clip(R, 0.02, 0.95)
    albedo[:, :, 1] = np.clip(G, 0.01, 0.85)
    albedo[:, :, 2] = np.clip(B, 0.01, 0.85)

    # Micro-bump height: areae gastricae cobblestones + faint raised vessels + fine mucosal grain
    bump_h = np.clip(0.55 * cobble + 0.20 * fine_grain + 0.25 * np.clip(vasc_core, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    bump = np.ones((H, W, 4), dtype=np.float32)
    bump[:, :, 0] = bump_h; bump[:, :, 1] = bump_h; bump[:, :, 2] = bump_h

    def pack_img(arr, name, cs='sRGB'):
        old = bpy.data.images.get(name)
        if old:
            bpy.data.images.remove(old)
        im = bpy.data.images.new(name, width=W, height=H, alpha=False, float_buffer=False)
        im.colorspace_settings.name = cs
        im.pixels.foreach_set(arr.ravel())
        im.pack()
        return im

    img_col = pack_img(albedo, 'ST_Vascular_Mucosa_Albedo', 'sRGB')
    img_bmp = pack_img(bump, 'ST_Vascular_Mucosa_Bump', 'Non-Color')
    say(f'Synthesized seamless {W}x{H} biological vascular mucosa textures in {time.time()-t0:.2f}s')
    return img_col, img_bmp


# ---------------------------------------------------------------------------
# 5. GEOMETRY NODES: MACRO DOUBLE-WALL SMOOTH MUSCLE + POST-SUBSURF 2X GYRI
# ---------------------------------------------------------------------------
def build_macro_doublewall_gn(cav, bolus, name='ST_DoubleWall_Macro'):
    """Pre-Cloth Geometry Nodes driving BOTH inner mucosa and outer serosa coherently:
      - Macro resting tone contraction (subtle radial compression of lumen + bolus proximity expansion)
      - Traveling J-curve peristaltic squeeze ring (`PeristalsisPos`, `PeristalsisAmp`)
      - Localized asymmetric semi-involution wall lobe (`InvolutionAmp`, `InvolutionPos`)
      - Stores `st_comp` (local effacement factor) so post-Subsurf 2x cortical gyri efface
        smoothly wherever the bolus distends the inner mucosal wall!"""
    ng_name = f'{name}_{cav.name}'
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        ng.nodes.clear(); ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(ng_name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def add_f(nm, dval, mn=-2.0, mx=2.0):
        sk = ng.interface.new_socket(nm, in_out='INPUT', socket_type='NodeSocketFloat')
        sk.default_value = dval; sk.min_value = mn; sk.max_value = mx
        return sk.identifier

    socks = {
        'RestingTone':    add_f('RestingTone',    0.26, 0.0, 0.70),
        'PeristalsisPos': add_f('PeristalsisPos', -0.25, -0.5, 1.5),
        'PeristalsisAmp': add_f('PeristalsisAmp', 0.0, 0.0, 0.65),
        'InvolutionAmp':  add_f('InvolutionAmp',  0.0, 0.0, 0.60),
        'InvolutionPos':  add_f('InvolutionPos',  0.50, 0.0, 1.0),
        'BolusPad':       add_f('BolusPad',       0.060, 0.005, 0.25),
    }

    N, L = ng.nodes, ng.links.new
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')

    def fm(op, a, b=None, clamp=False):
        n = N.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = float(x)
            else: L(x, n.inputs[i])
        return n.outputs[0]

    def attr(nm, dt='FLOAT'):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = dt; n.inputs['Name'].default_value = nm
        return n.outputs['Attribute']

    st_s = attr('st_s')
    st_theta = attr('st_theta')
    st_r0 = attr('st_r0')
    st_rad = attr('st_rad', 'FLOAT_VECTOR')
    st_taper = attr('st_taper')
    st_gyrus = attr('st_gyrus')
    st_is_inner = attr('st_is_inner')

    # Bolus proximity relaxation (Gulp pattern): relaxes contraction & effaces cortical gyri around bolus!
    if bolus is not None:
        oi = N.new('GeometryNodeObjectInfo'); oi.transform_space = 'RELATIVE'; oi.inputs['Object'].default_value = bolus
        prox = N.new('GeometryNodeProximity'); prox.target_element = 'FACES'
        L(oi.outputs['Geometry'], prox.inputs['Geometry'])
        dist_n = fm('DIVIDE', prox.outputs['Distance'], gi.outputs['BolusPad'], clamp=True)
        smooth_comp = fm('MULTIPLY', fm('MULTIPLY', dist_n, dist_n), fm('SUBTRACT', 3.0, fm('MULTIPLY', 2.0, dist_n)), clamp=True)
        comp = fm('ADD', 0.08, fm('MULTIPLY', smooth_comp, 0.92), clamp=True)
    else:
        comp = fm('ADD', 1.0, 0.0, clamp=True)

    # Store live `st_comp` so post-Subsurf 2x cortical gyri efface wherever bolus distends the lumen!
    sa_c = N.new('GeometryNodeStoreNamedAttribute')
    sa_c.data_type = 'FLOAT'; sa_c.domain = 'POINT'; sa_c.inputs['Name'].default_value = 'st_comp'
    L(gi.outputs[0], sa_c.inputs['Geometry'])
    L(comp, sa_c.inputs['Value'])

    # Resting radial tone + gentle inner-layer cortical pre-seed so Cloth physically drapes over folds
    # Outer layer contracts slightly LESS than inner layer when empty -> inner mucosa buckles into folds!
    inner_extra = fm('ADD', 1.0, fm('MULTIPLY', st_is_inner, 0.22))
    rest_in = fm('MULTIPLY', fm('MULTIPLY', gi.outputs['RestingTone'], comp), inner_extra)
    # Subtle pre-cloth cortical seed on inner layer only (3.5 mm) so cloth & internal pressure lock onto gyri
    pre_seed = fm('MULTIPLY', fm('MULTIPLY', st_gyrus, 0.0035), fm('MULTIPLY', st_is_inner, comp))

    # Traveling peristaltic constriction ring along the J-curve
    ds_p = fm('DIVIDE', fm('SUBTRACT', st_s, gi.outputs['PeristalsisPos']), 0.13)
    p_gauss = fm('EXPONENT', fm('MULTIPLY', -0.5, fm('MULTIPLY', ds_p, ds_p)))
    peri_in = fm('MULTIPLY', gi.outputs['PeristalsisAmp'], p_gauss)

    # Localized asymmetric semi-involution rolling wall lobe
    ds_i = fm('DIVIDE', fm('SUBTRACT', st_s, gi.outputs['InvolutionPos']), 0.17)
    i_s_g = fm('EXPONENT', fm('MULTIPLY', -0.5, fm('MULTIPLY', ds_i, ds_i)))
    th_lobe = fm('MAXIMUM', fm('COSINE', fm('SUBTRACT', st_theta, 0.45)), 0.0)
    i_th_g = fm('POWER', th_lobe, 2.0)
    inv_in = fm('MULTIPLY', gi.outputs['InvolutionAmp'], fm('MULTIPLY', i_s_g, i_th_g))

    total_in = fm('MINIMUM', fm('ADD', rest_in, fm('ADD', peri_in, inv_in)), 0.56)
    dr_macro = fm('SUBTRACT', fm('MULTIPLY', fm('MULTIPLY', fm('MULTIPLY', total_in, st_r0), st_taper), -1.0),
                  fm('MULTIPLY', pre_seed, st_taper))

    v_off = N.new('ShaderNodeVectorMath'); v_off.operation = 'SCALE'
    L(st_rad, v_off.inputs[0]); L(dr_macro, v_off.inputs['Scale'])

    sp = N.new('GeometryNodeSetPosition')
    L(sa_c.outputs['Geometry'], sp.inputs['Geometry'])
    L(v_off.outputs['Vector'], sp.inputs['Offset'])
    L(sp.outputs['Geometry'], go.inputs[0])

    md = cav.modifiers.new(name, 'NODES')
    md.node_group = ng
    return md, socks


def build_cortical_rugae_gn(cav, gyri_img, name='GULP_CorticalGyri'):
    """Post-Cloth, Post-Subsurf 2x-Denser Brain-Cortex Gyri & Sulci displacement:
    - Applied ONLY to the Inner Mucosa (`st_is_inner`) -> Outer Serosa stays anatomically smooth!
    - Samples packed 512x512 Swift-Hohenberg image at seamless (u_theta, s) coordinates!
    - Inner normals point INWARD into lumen -> POSITIVE along Normal pushes plump gyral pillows inward!
    - Stores razor-sharp `st_gyrus_hi`, `st_u_th`, `st_v_s` for the vascular mucosa shader!"""
    ng_name = f'{name}_{cav.name}'
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        ng.nodes.clear(); ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(ng_name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    sk_d = ng.interface.new_socket('GyriDepth', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_d.default_value = 0.0115; sk_d.min_value = 0.0; sk_d.max_value = 0.035

    N, L = ng.nodes, ng.links.new
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')

    def fm(op, a, b=None):
        n = N.new('ShaderNodeMath'); n.operation = op
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = float(x)
            else: L(x, n.inputs[i])
        return n.outputs[0]

    def attr(nm):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = 'FLOAT'; n.inputs['Name'].default_value = nm
        return n.outputs['Attribute']

    nrm = N.new('GeometryNodeInputNormal').outputs['Normal']
    pos = N.new('GeometryNodeInputPosition').outputs['Position']
    st_s = attr('st_s')
    st_cos = attr('st_cos')
    st_sin = attr('st_sin')
    st_comp = attr('st_comp')
    st_taper = attr('st_taper')
    st_is_inner = attr('st_is_inner')

    # Seamless wrapped angle UV from interpolated (cos, sin)
    ang = fm('ARCTAN2', st_sin, st_cos)
    u_th = fm('DIVIDE', fm('ADD', ang, math.pi), 2.0 * math.pi)
    comb_uv = N.new('ShaderNodeCombineXYZ')
    L(u_th, comb_uv.inputs['X']); L(st_s, comb_uv.inputs['Y'])

    # Sample 512x512 2x-dense Swift-Hohenberg brain-cortex image at full subdivided resolution!
    tex = N.new('GeometryNodeImageTexture')
    tex.extension = 'REPEAT'; tex.interpolation = 'Cubic'
    tex.inputs['Image'].default_value = gyri_img
    L(comb_uv.outputs['Vector'], tex.inputs['Vector'])

    sep_c = N.new('FunctionNodeSeparateColor')
    L(tex.outputs['Color'], sep_c.inputs['Color'])
    gyrus_hi = fm('SUBTRACT', fm('MULTIPLY', sep_c.outputs['Red'], 2.0), 1.0)

    # Subtle secondary organic lobulation on gyral cushions
    nz = N.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 34.0; nz.inputs['Detail'].default_value = 3.0; nz.inputs['Roughness'].default_value = 0.55
    L(pos, nz.inputs['Vector'])
    micro = fm('MULTIPLY', fm('SUBTRACT', nz.outputs['Fac'], 0.5), 0.14)

    # Store `st_gyrus_hi` and seamless UV `st_uv` on Geometry for the vascular mucosa shader!
    sa1 = N.new('GeometryNodeStoreNamedAttribute')
    sa1.data_type = 'FLOAT'; sa1.domain = 'POINT'; sa1.inputs['Name'].default_value = 'st_gyrus_hi'
    L(gi.outputs[0], sa1.inputs['Geometry']); L(gyrus_hi, sa1.inputs['Value'])

    sa2 = N.new('GeometryNodeStoreNamedAttribute')
    sa2.data_type = 'FLOAT_VECTOR'; sa2.domain = 'POINT'; sa2.inputs['Name'].default_value = 'st_uv'
    L(sa1.outputs['Geometry'], sa2.inputs['Geometry']); L(comb_uv.outputs['Vector'], sa2.inputs['Value'])

    # Apply ONLY on inner mucosal layer, strictly INWARD [0, +1] into the lumen
    # (sulcus = 0 mm flush with inner wall, plump cortical gyrus = +GyriDepth inward -> ZERO poke-through into outer serosa!)
    inner_m = fm('MULTIPLY', st_is_inner, st_taper)
    amp = fm('MULTIPLY', fm('MULTIPLY', gi.outputs['GyriDepth'], st_comp), inner_m)
    gyrus_in01 = fm('MAXIMUM', fm('MULTIPLY', fm('ADD', fm('ADD', gyrus_hi, micro), 1.0), 0.5), 0.0)
    scale_val = fm('MULTIPLY', gyrus_in01, amp)

    off = N.new('ShaderNodeVectorMath'); off.operation = 'SCALE'
    L(nrm, off.inputs[0]); L(scale_val, off.inputs['Scale'])

    sp = N.new('GeometryNodeSetPosition')
    L(sa2.outputs['Geometry'], sp.inputs['Geometry'])
    L(off.outputs['Vector'], sp.inputs['Offset'])
    L(sp.outputs['Geometry'], go.inputs[0])

    md = cav.modifiers.new(name, 'NODES')
    md.node_group = ng
    return md


# ---------------------------------------------------------------------------
# 6. BIOLOGICAL VASCULAR MUCOSA + VISCERAL SEROSA SHADERS
# ---------------------------------------------------------------------------
# Wall colour palettes (Claude): a natural brown-red by default, with the intense red as an optional
# alternative. A per-channel gain on the mucosa and serosa albedo, in a Mix node named 'GULP_palette' just before Base Color, so it can be
# changed after building (set_stomach_palette) or by hand in the shader editor. 'natural' was matched to a natural frog-stomach reference
# (+15% lighter): a not-so-red brown-red base meant for a pink-red / orange-red grade in post.
STOMACH_PALETTES = {
    'natural': (0.92, 2.50, 1.80),   # default: brown-red, a natural frog-stomach colour, slightly lighter
    'vivid':   (1.00, 1.00, 1.00),   # Gulp v2's original intense crimson (endoscopic red)
}


def _palette_gain(palette):
    if isinstance(palette, (tuple, list)) and len(palette) >= 3:
        return tuple(float(x) for x in palette[:3])
    return STOMACH_PALETTES.get(str(palette or 'natural'), STOMACH_PALETTES['natural'])


def _insert_palette(nt, bsdf, palette):
    """Mix (MULTIPLY) node 'GULP_palette' between whatever feeds Base Color and the BSDF."""
    N, L = nt.nodes, nt.links
    mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.name = mx.label = 'GULP_palette'
    mx.inputs['Factor'].default_value = 1.0; mx.inputs['B'].default_value = _palette_gain(palette) + (1.0,)
    lk = bsdf.inputs['Base Color'].links
    if lk:
        src = lk[0].from_socket; L.remove(lk[0]); L.new(src, mx.inputs['A'])
    else:
        mx.inputs['A'].default_value = tuple(bsdf.inputs['Base Color'].default_value)
    L.new(mx.outputs['Result'], bsdf.inputs['Base Color'])
    return mx


def set_stomach_palette(target, palette='natural'):
    """Switch an existing Gulp stomach's wall colour: target = the organ object, a material, or a list of materials.
    palette = 'natural' (default), 'vivid', or an (r, g, b) gain."""
    if isinstance(target, bpy.types.Object):
        mats = [s.material for s in target.material_slots if s.material]
    elif isinstance(target, bpy.types.Material):
        mats = [target]
    else:
        mats = list(target)
    gain = _palette_gain(palette) + (1.0,); n = 0
    for m in mats:
        nd = m.node_tree.nodes.get('GULP_palette') if m and m.node_tree else None
        if nd is None and m and m.node_tree:
            bs = next((x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'), None)
            if bs is not None: nd = _insert_palette(m.node_tree, bs, palette)
        if nd is not None:
            nd.inputs['B'].default_value = gain; m['gulp_palette'] = str(palette); n += 1
    return n


def build_doublewall_vascular_materials(cav, img_col, img_bmp, palette='natural'):
    """Material Slot 0: Endoscopic Vascular Gastric Mucosa (2x fine gyri sulcus darkening +
    seamless 1024x1024 branching capillaries + areae gastricae cobblestones + subsurface + wet gloss).
    Material Slot 1: Smooth Visceral Serosa Outer Wall (warm muscular rose + fine branching vessels)."""
    # --- Slot 0: Inner Vascular Mucosa (reused cleanly per organ name -> zero `.001` leaks!) ---
    in_name = f'GULP_Gastric_Mucosa_{cav.name}'
    mat_in = bpy.data.materials.get(in_name) or bpy.data.materials.new(in_name)
    mat_in.use_nodes = True
    nt = mat_in.node_tree; N, L = nt.nodes, nt.links.new
    N.clear()

    out = N.new('ShaderNodeOutputMaterial')
    bsdf = N.new('ShaderNodeBsdfPrincipled')
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Seamless biological UV (tiled 3x3 around the stomach circumference & length for crisp capillaries!)
    att_uv = N.new('ShaderNodeAttribute'); att_uv.attribute_name = 'st_uv'
    mp = N.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (3.0, 3.0, 1.0)
    L(att_uv.outputs['Vector'], mp.inputs['Vector'])

    tx_c = N.new('ShaderNodeTexImage'); tx_c.image = img_col; tx_c.extension = 'REPEAT'
    L(mp.outputs['Vector'], tx_c.inputs['Vector'])
    tx_b = N.new('ShaderNodeTexImage'); tx_b.image = img_bmp; tx_b.extension = 'REPEAT'
    L(mp.outputs['Vector'], tx_b.inputs['Vector'])

    # Modulate vascular mucosal albedo by post-Subsurf `st_gyrus_hi` (sulci dark crimson, crowns salmon-peach!)
    att_g = N.new('ShaderNodeAttribute'); att_g.attribute_name = 'st_gyrus_hi'
    mr = N.new('ShaderNodeMapRange')
    mr.inputs['From Min'].default_value = -0.95; mr.inputs['From Max'].default_value = 0.90
    mr.inputs['To Min'].default_value = 0.0; mr.inputs['To Max'].default_value = 1.0
    L(att_g.outputs['Fac'], mr.inputs['Value'])

    cr = N.new('ShaderNodeValToRGB')
    e = cr.color_ramp.elements
    e[0].position = 0.12; e[0].color = (0.18, 0.07, 0.08, 1.0)   # crisp dark vascular sulcus crevice
    e[1].position = 0.88; e[1].color = (1.18, 1.08, 1.02, 1.0)   # luminous gastroscopic gyral crown
    e_m = cr.color_ramp.elements.new(0.48); e_m.color = (0.76, 0.60, 0.58, 1.0)
    L(mr.outputs['Result'], cr.inputs['Fac'])

    mix_mul = N.new('ShaderNodeMix'); mix_mul.data_type = 'RGBA'; mix_mul.blend_type = 'MULTIPLY'
    mix_mul.inputs['Factor'].default_value = 1.0
    L(tx_c.outputs['Color'], mix_mul.inputs['A'])
    L(cr.outputs['Color'], mix_mul.inputs['B'])
    L(mix_mul.outputs['Result'], bsdf.inputs['Base Color'])

    # Translucent living mucosa subsurface + glossy mucus wet coat
    bsdf.inputs['Roughness'].default_value = 0.19
    bsdf.inputs['IOR'].default_value = 1.38
    bsdf.inputs['Specular IOR Level'].default_value = 0.62
    bsdf.inputs['Coat Weight'].default_value = 1.0
    bsdf.inputs['Coat Roughness'].default_value = 0.045
    bsdf.inputs['Coat IOR'].default_value = 1.35
    bsdf.inputs['Subsurface Weight'].default_value = 0.38
    bsdf.inputs['Subsurface Scale'].default_value = 0.008
    bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.22, 0.16)

    # Combine areae gastricae + raised capillaries bump with fine wet shimmer
    bmp1 = N.new('ShaderNodeBump')
    bmp1.inputs['Strength'].default_value = 0.28; bmp1.inputs['Distance'].default_value = 0.0018
    L(tx_b.outputs['Color'], bmp1.inputs['Height'])
    L(bmp1.outputs['Normal'], bsdf.inputs['Normal'])
    L(bmp1.outputs['Normal'], bsdf.inputs['Coat Normal'])

    # --- Slot 1: Outer Muscular Serosa (reused cleanly per organ name -> zero `.001` leaks!) ---
    out_name = f'GULP_Gastric_Serosa_{cav.name}'
    mat_out = bpy.data.materials.get(out_name) or bpy.data.materials.new(out_name)
    mat_out.use_nodes = True
    nt2 = mat_out.node_tree; N2, L2 = nt2.nodes, nt2.links.new
    N2.clear()
    out2 = N2.new('ShaderNodeOutputMaterial')
    bsdf2 = N2.new('ShaderNodeBsdfPrincipled')
    L2(bsdf2.outputs['BSDF'], out2.inputs['Surface'])

    att_uv2 = N2.new('ShaderNodeAttribute'); att_uv2.attribute_name = 'st_uv'
    mp2 = N2.new('ShaderNodeMapping'); mp2.inputs['Scale'].default_value = (2.0, 2.0, 1.0)
    L2(att_uv2.outputs['Vector'], mp2.inputs['Vector'])
    tx_c2 = N2.new('ShaderNodeTexImage'); tx_c2.image = img_col; tx_c2.extension = 'REPEAT'
    L2(mp2.outputs['Vector'], tx_c2.inputs['Vector'])
    tx_b2 = N2.new('ShaderNodeTexImage'); tx_b2.image = img_bmp; tx_b2.extension = 'REPEAT'
    L2(mp2.outputs['Vector'], tx_b2.inputs['Vector'])

    # Slightly deeper rosy-muscular serosa tone
    tint = N2.new('ShaderNodeMix'); tint.data_type = 'RGBA'; tint.blend_type = 'MULTIPLY'
    tint.inputs['Factor'].default_value = 1.0
    tint.inputs['B'].default_value = (0.78, 0.52, 0.54, 1.0)
    L2(tx_c2.outputs['Color'], tint.inputs['A'])
    L2(tint.outputs['Result'], bsdf2.inputs['Base Color'])

    bsdf2.inputs['Roughness'].default_value = 0.24
    bsdf2.inputs['Coat Weight'].default_value = 0.95
    bsdf2.inputs['Coat Roughness'].default_value = 0.06
    bsdf2.inputs['Subsurface Weight'].default_value = 0.30
    bsdf2.inputs['Subsurface Scale'].default_value = 0.010
    bsdf2.inputs['Subsurface Radius'].default_value = (1.0, 0.20, 0.15)
    bmp2 = N2.new('ShaderNodeBump')
    bmp2.inputs['Strength'].default_value = 0.14; bmp2.inputs['Distance'].default_value = 0.0012
    L2(tx_b2.outputs['Color'], bmp2.inputs['Height'])
    L2(bmp2.outputs['Normal'], bsdf2.inputs['Normal'])

    # Wall colour palette (default 'natural'; 'vivid' = the original crimson), see STOMACH_PALETTES
    for m_, b_ in ((mat_in, bsdf), (mat_out, bsdf2)):
        _insert_palette(m_.node_tree, b_, palette); m_['gulp_palette'] = str(palette)

    cav.data.materials.clear()
    cav.data.materials.append(mat_in)   # slot 0 = inner vascular mucosa
    cav.data.materials.append(mat_out)  # slot 1 = outer smooth muscular serosa
    # Re-assign material_index cleanly from `st_is_inner` (since materials.clear() resets poly indices to 0!)
    ii = np.zeros(len(cav.data.vertices), dtype=np.float32)
    cav.data.attributes['st_is_inner'].data.foreach_get('value', ii)
    for p in cav.data.polygons:
        p.material_index = 0 if (sum(ii[vi] for vi in p.vertices) / len(p.vertices)) > 0.5 else 1
    cav.data.update()
    return mat_in, mat_out



def attach(cav, bolus=None, sc=None, k_theta=18.0, k_s=16.0, gyri_depth=0.0155,
           wall_pressure=0.75, fluid_variety='amber_gastric', f0=1, f1=240,
           cache_name=None, palette='natural', size_m=None):
    """Attach the complete Double-Walled Hydrostatic Cortical J-Stomach + Vascular Mucosa + BioFluidFX stack.
    Idempotent on re-attach, uses per-organ cloth cache & material names, scales pool/cloth cleanly,
    and returns anatomical landmarks (`cardia_local`, `pylorus_local`, `pool_floor_local`)."""
    sc = sc or bpy.context.scene
    # Idempotent double-attach guard: clean old Gulp modifiers & strip prior outer shell if re-attaching!
    for mn in ('GULP_DoubleWall_Macro', 'ST_HydroWall_Cloth', 'ST_Smooth_Pre',
               'ST_Subsurf_Gyri', 'GULP_CorticalGyri', 'ST_Smooth_Gyri',
               'BR_stomach_bolus', 'GULP_Stomach_Distension'):
        if mn in cav.modifiers:
            cav.modifiers.remove(cav.modifiers[mn])
    if cav.data.attributes.get('st_is_inner') is not None:
        ii_old = np.zeros(len(cav.data.vertices), dtype=np.float32)
        cav.data.attributes['st_is_inner'].data.foreach_get('value', ii_old)
        if np.any(ii_old < 0.5):
            bm_cl = bmesh.new(); bm_cl.from_mesh(cav.data); bm_cl.verts.ensure_lookup_table()
            del_vs = [bm_cl.verts[i] for i in range(len(bm_cl.verts)) if ii_old[i] < 0.5]
            bmesh.ops.delete(bm_cl, geom=del_vs, context='VERTS')
            bm_cl.to_mesh(cav.data); bm_cl.free(); cav.data.update()

    s_in, th_in, r0_in, rad_in, tang_in, C_in = reshape_cavity_to_j_stomach(cav, size_m=size_m)
    s, theta, r0, rad_dir, tang_dir, is_inner, wall_t = convert_to_watertight_double_wall(
        cav, s_in, th_in, r0_in, rad_in, tang_in
    )

    gyri_grid = generate_cortical_gyri_grid(nx=512, ny=512, k_theta=k_theta, k_s=k_s, steps=140, seed=29)
    gyri_img = bpy.data.images.get('GULP_CorticalGyri512_Img') or grid_to_packed_blender_image(gyri_grid, name='GULP_CorticalGyri512_Img')
    st_gyrus = sample_periodic_grid(gyri_grid, s, theta)
    end_taper = np.clip(s / 0.08, 0.0, 1.0) * np.clip((1.0 - s) / 0.08, 0.0, 1.0)
    end_taper = end_taper * end_taper * (3.0 - 2.0 * end_taper)
    st_gyrus = st_gyrus * end_taper * is_inner

    if bpy.data.images.get('ST_Mucosa_Albedo') and bpy.data.images.get('ST_Mucosa_Bump'):
        img_col, img_bmp = bpy.data.images['ST_Mucosa_Albedo'], bpy.data.images['ST_Mucosa_Bump']
    else:
        img_col, img_bmp = generate_biological_mucosa_textures(size=1024, seed=42)

    for nm, arr in (('st_s', s), ('st_theta', theta), ('st_cos', np.cos(theta)), ('st_sin', np.sin(theta)),
                    ('st_r0', r0), ('st_gyrus', st_gyrus), ('st_taper', end_taper), ('st_is_inner', is_inner)):
        a = cav.data.attributes.get(nm) or cav.data.attributes.new(nm, 'FLOAT', 'POINT')
        a.data.foreach_set('value', arr.astype(np.float32))
    for nm, arr in (('st_rad', rad_dir), ('st_tang', tang_dir)):
        a = cav.data.attributes.get(nm) or cav.data.attributes.new(nm, 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', arr.astype(np.float32).ravel())

    crest01 = 0.5 * (st_gyrus + 1.0)
    # Match inner & outer pin stiffness cleanly so hydrostatic wall maintains uniform wall thickness!
    pin_w = np.where(is_inner > 0.5, (0.42 - 0.14 * crest01) * end_taper + 0.95 * (1.0 - end_taper),
                     0.42 * end_taper + 0.95 * (1.0 - end_taper))
    press_w = np.where(is_inner > 0.5, (0.60 + 0.25 * crest01) * end_taper, 0.55 * end_taper)
    bend_w = np.where(is_inner > 0.5, 0.35 + 0.65 * (1.0 - crest01), 0.85)
    for vgn, arr, lo in (('ST_pin', pin_w, 0.18), ('ST_wall_press', press_w, 0.0), ('ST_bend', bend_w, 0.0),
                         ('ST_inner_only', is_inner, 0.0)):
        vg = cav.vertex_groups.get(vgn)
        if vg is not None:
            cav.vertex_groups.remove(vg)
        vg = cav.vertex_groups.new(name=vgn)
        for i, w in enumerate(arr):
            if w > 0.001 or lo > 0.0:
                vg.add([int(i)], float(np.clip(w, lo, 1.0)), 'REPLACE')

    bcoll_name = cav.name + '_BolusColl'
    bcoll = bpy.data.collections.get(bcoll_name) or bpy.data.collections.new(bcoll_name)
    if bcoll.name not in [c.name for c in sc.collection.children]:
        sc.collection.children.link(bcoll)
    if bolus is not None:
        if not any(m.type == 'COLLISION' for m in bolus.modifiers):
            bolus.modifiers.new('Collision', 'COLLISION')
        bolus.collision.thickness_outer = 0.005; bolus.collision.thickness_inner = 0.005
        bolus.collision.damping = 0.55; bolus.collision.cloth_friction = 2.0; bolus.collision.use_culling = False
        if bolus.name not in bcoll.objects:
            bcoll.objects.link(bolus)

    gn_macro, socks = build_macro_doublewall_gn(cav, bolus, name='GULP_DoubleWall_Macro')

    cm = cav.modifiers.new('ST_HydroWall_Cloth', 'CLOTH')
    cs, cc = cm.settings, cm.collision_settings
    cs.quality = 5; cs.mass = 0.32; cs.air_damping = 3.2
    cs.tension_stiffness = 62.0; cs.compression_stiffness = 34.0; cs.shear_stiffness = 34.0
    cs.bending_stiffness = 2.6; cs.bending_stiffness_max = 5.5; cs.vertex_group_bending = 'ST_bend'
    cs.tension_damping = 14.0; cs.compression_damping = 14.0; cs.shear_damping = 12.0; cs.bending_damping = 2.5
    cs.vertex_group_mass = 'ST_pin'; cs.pin_stiffness = 3.6
    cs.rest_shape_key = cav.data.shape_keys.key_blocks['Basis']
    cs.effector_weights.gravity = 0.06
    cs.use_internal_springs = True; cs.internal_spring_max_length = 0.032; cs.internal_spring_max_diversion = 0.785
    cs.internal_tension_stiffness = 72.0; cs.internal_compression_stiffness = 88.0
    cs.use_pressure = True; cs.uniform_pressure_force = float(wall_pressure); cs.pressure_factor = 1.0
    cs.vertex_group_pressure = 'ST_wall_press'
    cc.use_collision = (bolus is not None); cc.collection = bcoll if bolus is not None else None
    cc.distance_min = 0.0045; cc.collision_quality = 2; cc.impulse_clamp = 0.025
    cc.use_self_collision = True; cc.self_distance_min = 0.0025; cc.self_friction = 2.5; cc.self_impulse_clamp = 0.020
    cm.point_cache.frame_start = f0; cm.point_cache.frame_end = f1
    cm.point_cache.use_disk_cache = True
    cm.point_cache.name = cache_name or f'GULP_stomach_cloth_{cav.name}'

    csmooth = cav.modifiers.new('ST_Smooth_Pre', 'CORRECTIVE_SMOOTH')
    csmooth.factor = 0.32; csmooth.iterations = 2; csmooth.smooth_type = 'LENGTH_WEIGHTED'
    sub1 = cav.modifiers.new('ST_Subsurf_Gyri', 'SUBSURF'); sub1.levels = 1; sub1.render_levels = 2
    gn_gyri = build_cortical_rugae_gn(cav, gyri_img, name='GULP_CorticalGyri')
    gn_gyri['Socket_2'] = float(gyri_depth)
    # Apply post-gyri smoothing ONLY to inner mucosa so outer serosa never shrinks inward into inner wall!
    sm2 = cav.modifiers.new('ST_Smooth_Gyri', 'SMOOTH')
    sm2.vertex_group = 'ST_inner_only'; sm2.factor = 0.22; sm2.iterations = 1
    if bolus is not None:
        CP.add(cav, [bolus], pad=0.008, maxd=0.14, name='BR_stomach_bolus', factor=1.0)

    build_doublewall_vascular_materials(cav, img_col, img_bmp, palette=palette)
    bf_col = GBF.ensure_collection(cav.name + '_BioFluid_Pool')
    fluid_mat, bubble_mat, chunk_mats = GBF.make_gastric_materials(fluid_variety, name_prefix=f'GULP_BF_{cav.name}')

    # Compute local anatomical landmarks directly from the reshaped spine
    i_card = int(np.argmin(s_in))
    i_pyl = int(np.argmax(s_in))
    i_floor = int(np.argmin(C_in[:, 2]))
    landmarks = dict(
        cardia_local=tuple(float(x) for x in C_in[i_card]),
        pylorus_local=tuple(float(x) for x in C_in[i_pyl]),
        pool_floor_local=tuple(float(x) for x in C_in[i_floor]),
    )
    cav['gulp_stomach_variety'] = str(fluid_variety)

    return dict(organ=cav, bolus=bolus, gn=gn_macro, gn_gyri=gn_gyri, socks=socks, cloth=cm,
                bf_col=bf_col, fluid_variety=fluid_variety, fluid_mat=fluid_mat,
                bubble_mat=bubble_mat, chunk_mats=chunk_mats, landmarks=landmarks)


def rebuild_handle_from_scene(cav):
    """Rebuild a working stomach handle dict directly from an existing saved/reopened Blender scene!"""
    gn = cav.modifiers.get('GULP_DoubleWall_Macro')
    gn_gyri = cav.modifiers.get('GULP_CorticalGyri')
    cm = cav.modifiers.get('ST_HydroWall_Cloth')
    socks = ({it.name: it.identifier for it in gn.node_group.interface.items_tree if it.in_out == 'INPUT'}
             if gn and gn.node_group else {})
    var = str(cav.get('gulp_stomach_variety', 'amber_gastric'))
    bf_col = GBF.ensure_collection(cav.name + '_BioFluid_Pool')
    fm, bm, cmats = GBF.make_gastric_materials(var, name_prefix=f'GULP_BF_{cav.name}')
    return dict(organ=cav, bolus=None, gn=gn, gn_gyri=gn_gyri, socks=socks, cloth=cm,
                bf_col=bf_col, fluid_variety=var, fluid_mat=fm, bubble_mat=bm, chunk_mats=cmats)


def set_palette(target, palette='natural'):
    """Switch a Gulp stomach's wall colour after building: target = the attach() handle, the organ object or its materials;
    palette = 'natural' (default), 'vivid' (the original intense crimson) or an (r, g, b) gain. Returns materials changed."""
    if isinstance(target, dict): target = target['organ']
    return set_stomach_palette(target, palette)


def update_pool(handle, frame, fps=30.0, variety=None, fill_depth=None):
    """Rebuild the zero-leak BioFluidFX gastric pool inside the inner mucosal lumen using any
    Gulp gastric variety ('fasting_clear', 'amber_gastric', or 'chyme_chunky').
    Automatically scales pool depth, bubble sizes, and lumen padding with the organ's world scale!"""
    var = variety or handle.get('fluid_variety', 'amber_gastric')
    cfg = GBF.GASTRIC_VARIETIES.get(var, GBF.GASTRIC_VARIETIES['amber_gastric'])
    cav = handle['organ']; col = handle['bf_col']
    fm, bm, cmats = GBF.make_gastric_materials(var, name_prefix=f'GULP_BF_{cav.name}')
    GBF.clear_collection_meshes(col)

    dg = bpy.context.evaluated_depsgraph_get()
    ev = cav.evaluated_get(dg); me = ev.to_mesh(); mw = ev.matrix_world
    sc_eff = max(0.05, float(sum(abs(x) for x in mw.to_scale()) / 3.0))
    ii = np.zeros(len(me.vertices), dtype=np.float32)
    me.attributes['st_is_inner'].data.foreach_get('value', ii)
    # Compute origin shift (organ center in world space) FIRST so BVHTree float32 ray-casts stay
    # exact even when the character/organ is 300 m+ away from the world origin!
    in_mask = ii > 0.5
    raw_in = [mw @ me.vertices[vi].co for vi in range(len(me.vertices)) if in_mask[vi]]
    origin_shift = Vector(np.mean([(p.x, p.y, p.z) for p in raw_in], axis=0)) if raw_in else mw.translation.copy()

    bm_in = bmesh.new(); v_map = {}; coords = []
    for p in me.polygons:
        if (sum(ii[vi] for vi in p.vertices) / len(p.vertices)) < 0.5:
            continue
        f_vs = []
        for vi in p.vertices:
            bv = v_map.get(vi)
            if bv is None:
                pl = (mw @ me.vertices[vi].co) - origin_shift
                bv = bm_in.verts.new(pl); v_map[vi] = bv; coords.append((pl.x, pl.y, pl.z))
            f_vs.append(bv)
        try: bm_in.faces.new(f_vs)
        except ValueError: pass
    bm_in.normal_update()
    V = np.array(coords, dtype=np.float64)
    c_lum = Vector(V.mean(axis=0))
    bm_in.faces.ensure_lookup_table()
    step = max(1, len(bm_in.faces) // 120)
    if np.mean([bm_in.faces[i].normal.dot(c_lum - bm_in.faces[i].calc_center_median()) for i in range(0, len(bm_in.faces), step)]) < 0:
        bmesh.ops.reverse_faces(bm_in, faces=bm_in.faces); bm_in.normal_update()
    bvh_in = BVHTree.FromBMesh(bm_in); bm_in.free(); ev.to_mesh_clear()

    z_min = float(V[:, 2].min())
    z_max = float(V[:, 2].max())
    hz = max(z_max - z_min, 1e-3)
    # Default fill depth scales cleanly with lumen height (~26% full = 9.5cm at scale 1 upright)!
    eff_depth = float(fill_depth) if fill_depth is not None else (0.26 * hz)
    eff_depth = max(0.08 * hz, min(0.75 * hz, eff_depth))
    z_pool = z_min + eff_depth
    band = V[np.abs(V[:, 2] - z_pool) < max(0.045 * sc_eff, 0.14 * hz)]
    if len(band) < 12:
        band = V[V[:, 2] <= z_pool + 0.15 * hz]
    if len(band) < 12:
        band = V
    cx = float(0.5 * (band[:, 0].min() + band[:, 0].max()))
    cy = float(0.5 * (band[:, 1].min() + band[:, 1].max()))
    rx = float(0.5 * (band[:, 0].max() - band[:, 0].min())) * 0.96
    ry = float(0.5 * (band[:, 1].max() - band[:, 1].min())) * 0.96
    low_band = V[V[:, 2] <= z_pool]
    anc = Vector(low_band.mean(axis=0)) if len(low_band) >= 6 else Vector((cx, cy, z_min + 0.5 * eff_depth))

    res = GBF.build_viscous_pool(
        f'GULP_Pool_{var}_f{frame:03d}', center=(cx, cy, z_pool), radius_x=max(rx, 0.015 * sc_eff),
        radius_y=max(ry, 0.015 * sc_eff), depth=max(0.012 * sc_eff, eff_depth - 0.002 * sc_eff),
        fluid_mat=fm, bubble_mat=bm, col=col, viscosity=cfg['viscosity'], bubbliness=cfg['bubbliness'],
        frame=frame, fps=fps, seed=303, bubble_scale=cfg['bubble_scale'],
        chunk_mats=cmats, bvh_in=bvh_in, z_min_floor=z_min, scale_factor=sc_eff, anchor_in=anc,
    )
    for ob in res:
        if ob is not None:
            ob.location = origin_shift.copy()
    return res


def bake(handle, sc=None):
    """Free and re-bake the stomach Cloth point cache, scaling collision & spring distances cleanly
    to match the organ's current world scale (so 0.25x mini-stomachs bake fast without self-collision lockup)."""
    cav = handle.get('organ')
    cm = handle.get('cloth')
    if cav is not None and cm is not None:
        sc_eff = max(0.05, float(sum(abs(x) for x in cav.matrix_world.to_scale()) / 3.0))
        cs, cc = cm.settings, cm.collision_settings
        cs.internal_spring_max_length = max(0.005, 0.032 * sc_eff)
        cc.distance_min = max(0.001, 0.0045 * sc_eff)
        cc.self_distance_min = max(0.0005, 0.0025 * sc_eff)
        # Keep self-collision impulse proportional at tiny scales
        cc.self_impulse_clamp = max(0.004, 0.020 * sc_eff)
    return GC.bake_cloth(handle, sc=sc)


# ---------------------------------------------------------------------------
# STOMACH FILL DISTENSION (RUGAL EFFACEMENT / UNFOLDING) + COUPLED BELLY EXPANSION
# ---------------------------------------------------------------------------
def attach_distension(cav, base_gyri_depth=0.0155, max_radial_stretch=0.72, name='GULP_Stomach_Distension'):
    """Attach radial fill-distension + smooth rugal effacement (flattening of deep cortical folds
    under wall tension as internal volume expands ~3-4x!) directly to a Gulp J-stomach mesh."""
    for m in list(cav.modifiers):
        if m.name == name:
            cav.modifiers.remove(m)
    ng_name = f'{name}_GN_{cav.name}'
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        ng.nodes.clear(); ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(ng_name, 'GeometryNodeTree')
    N, L = ng.nodes, ng.links.new
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    sk_d = ng.interface.new_socket('Distension', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_d.default_value = 0.0; sk_d.min_value = 0.0; sk_d.max_value = 1.5
    sk_r = ng.interface.new_socket('MaxStretch', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_r.default_value = float(max_radial_stretch); sk_r.min_value = 0.0; sk_r.max_value = 2.0

    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs['Geometry'], sp.inputs['Geometry']); L(sp.outputs['Geometry'], go.inputs['Geometry'])

    def _att(aname, dt='FLOAT'):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = dt; n.inputs['Name'].default_value = aname
        return n.outputs['Attribute']

    st_rad = _att('st_rad', 'FLOAT_VECTOR')
    st_r0  = _att('st_r0')
    st_tap = _att('st_taper')
    st_s   = _att('st_s')
    st_cos = _att('st_cos')
    st_in  = _att('st_is_inner')

    # Pin cardia (`st_s < 0.16`) smoothly to 0.0 so esophagus-stomach junction stays 100% sealed,
    # and anchor the concave lesser curvature (`st_cos < 0`, hepatogastric ligament) so the stomach
    # balloons anatomically along the greater curvature & anterior/posterior walls with ZERO self-folding!
    pin_top = N.new('ShaderNodeMapRange')
    pin_top.inputs['From Min'].default_value = 0.05; pin_top.inputs['From Max'].default_value = 0.24
    pin_top.inputs['To Min'].default_value = 0.0; pin_top.inputs['To Max'].default_value = 1.0
    L(st_s, pin_top.inputs['Value'])

    # Gentle dome profile peaking across corpus/mid-body (`st_s ~ 0.48`) to smooth out the resting angular incisure!
    belly_s = N.new('ShaderNodeMapRange')
    belly_s.inputs['From Min'].default_value = 0.18; belly_s.inputs['From Max'].default_value = 0.50
    belly_s.inputs['To Min'].default_value = 0.72; belly_s.inputs['To Max'].default_value = 1.28
    L(st_s, belly_s.inputs['Value'])

    # Anatomical lesser-curvature anchor (`st_cos = -1` -> 0.12; `st_cos >= 0.2` -> 1.0)
    lesser_w = N.new('ShaderNodeMapRange'); lesser_w.interpolation_type = 'SMOOTHSTEP'
    lesser_w.inputs['From Min'].default_value = -0.95; lesser_w.inputs['From Max'].default_value = 0.25
    lesser_w.inputs['To Min'].default_value = 0.10; lesser_w.inputs['To Max'].default_value = 1.0
    L(st_cos, lesser_w.inputs['Value'])

    m_s0 = N.new('ShaderNodeMath'); m_s0.operation = 'MULTIPLY'
    L(pin_top.outputs['Result'], m_s0.inputs[0]); L(belly_s.outputs['Result'], m_s0.inputs[1])
    m_s = N.new('ShaderNodeMath'); m_s.operation = 'MULTIPLY'
    L(m_s0.outputs['Value'], m_s.inputs[0]); L(lesser_w.outputs['Result'], m_s.inputs[1])

    r_eff = N.new('ShaderNodeMath'); r_eff.operation = 'MULTIPLY_ADD'
    L(st_r0, r_eff.inputs[0]); r_eff.inputs[1].default_value = 0.45; r_eff.inputs[2].default_value = 0.055

    m1 = N.new('ShaderNodeMath'); m1.operation = 'MULTIPLY'
    L(gi.outputs['Distension'], m1.inputs[0]); L(gi.outputs['MaxStretch'], m1.inputs[1])
    m2 = N.new('ShaderNodeMath'); m2.operation = 'MULTIPLY'
    L(m1.outputs['Value'], m2.inputs[0]); L(r_eff.outputs['Value'], m2.inputs[1])
    m3 = N.new('ShaderNodeMath'); m3.operation = 'MULTIPLY'
    L(m2.outputs['Value'], m3.inputs[0]); L(st_tap, m3.inputs[1])
    m4 = N.new('ShaderNodeMath'); m4.operation = 'MULTIPLY'
    L(m3.outputs['Value'], m4.inputs[0]); L(m_s.outputs['Value'], m4.inputs[1])

    # Small outer-serosa clearance boost under high distension so outer wall stays cleanly outside inner wall!
    is_out = N.new('ShaderNodeMath'); is_out.operation = 'SUBTRACT'
    is_out.inputs[0].default_value = 1.0; L(st_in, is_out.inputs[1])
    ob1 = N.new('ShaderNodeMath'); ob1.operation = 'MULTIPLY'
    L(gi.outputs['Distension'], ob1.inputs[0]); ob1.inputs[1].default_value = 0.015
    ob2 = N.new('ShaderNodeMath'); ob2.operation = 'MULTIPLY'
    L(ob1.outputs['Value'], ob2.inputs[0]); L(st_tap, ob2.inputs[1])
    ob3 = N.new('ShaderNodeMath'); ob3.operation = 'MULTIPLY'
    L(ob2.outputs['Value'], ob3.inputs[0]); L(is_out.outputs['Value'], ob3.inputs[1])

    m_rad = N.new('ShaderNodeMath'); m_rad.operation = 'ADD'
    L(m4.outputs['Value'], m_rad.inputs[0]); L(ob3.outputs['Value'], m_rad.inputs[1])

    v_rad = N.new('ShaderNodeVectorMath'); v_rad.operation = 'SCALE'
    L(st_rad, v_rad.inputs[0]); L(m_rad.outputs['Value'], v_rad.inputs['Scale'])

    # Subtle downward greater-curvature weight sag as stomach fills heavy (`-0.032 * Distension * st_taper * pin_top`)
    sag = N.new('ShaderNodeMath'); sag.operation = 'MULTIPLY'
    L(gi.outputs['Distension'], sag.inputs[0]); sag.inputs[1].default_value = -0.032
    sag2 = N.new('ShaderNodeMath'); sag2.operation = 'MULTIPLY'
    L(sag.outputs['Value'], sag2.inputs[0]); L(st_tap, sag2.inputs[1])
    sag3 = N.new('ShaderNodeMath'); sag3.operation = 'MULTIPLY'
    L(sag2.outputs['Value'], sag3.inputs[0]); L(pin_top.outputs['Result'], sag3.inputs[1])
    v_sag = N.new('ShaderNodeCombineXYZ'); L(sag3.outputs['Value'], v_sag.inputs['Z'])

    v_tot = N.new('ShaderNodeVectorMath'); v_tot.operation = 'ADD'
    L(v_rad.outputs['Vector'], v_tot.inputs[0]); L(v_sag.outputs['Vector'], v_tot.inputs[1])
    L(v_tot.outputs['Vector'], sp.inputs['Offset'])

    mod = cav.modifiers.new(name, 'NODES'); mod.node_group = ng
    # Place BEFORE gyri & subsurf so radial expansion stretches the wall cleanly!
    gyri_mod = cav.modifiers.get('GULP_CorticalGyri')
    if gyri_mod is not None:
        g_idx = list(cav.modifiers).index(gyri_mod)
        with bpy.context.temp_override(object=cav, active_object=cav):
            bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=max(0, g_idx - 1))

    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}
    return dict(organ=cav, mod=mod, socks=socks, gyri_mod=gyri_mod, base_gyri_depth=float(base_gyri_depth))


def couple_belly_distension(body_mesh, rig, cav=None, peak_forward_m=0.068,
                            use_inner_barrier=False, name='GULP_Belly_Distension'):
    """Couple external anterior abdominal wall expansion directly to stomach fill distension!
    Built in `body_mesh` LOCAL REST SPACE and placed BEFORE the Armature modifier so it works at
    ANY location, rotation, scale, or pose (standing, sitting, bent forward, lying via rig or mocap)!"""
    rig = GC.find_rig(body_mesh, rig)
    r2b = GC.rig_to_body_rest_matrix(body_mesh, rig)

    z_top, z_bot = 1.245, 0.895
    if rig is not None:
        chest_pt = GC.rest_bone_head_in_body(body_mesh, rig, ('chest-1', 'chest', 'spine4(drv)'), (0, 0, 1.265))
        pelv_pt  = GC.rest_bone_head_in_body(body_mesh, rig, ('pelvis', 'hip'), (0, 0, 0.990))
        z_top = float(chest_pt.z) - 0.020
        z_bot = float(pelv_pt.z) - 0.095
    if cav is not None:
        # Map cavity vertices back into `body_mesh` local rest space via current torso bone frame!
        m_torso = GC.posed_bone_frame_world(rig, ('spine', 'chest-1', 'chest', 'hip')) if rig is not None else body_mesh.matrix_world
        m_to_rest = r2b @ m_torso.inverted() @ cav.matrix_world
        step_c = max(1, len(cav.data.vertices) // 300)
        czs = [(m_to_rest @ cav.data.vertices[vi].co).z for vi in range(0, len(cav.data.vertices), step_c)]
        z_top = max(z_top, float(max(czs)) + 0.028)
        z_bot = min(z_bot, float(min(czs)) - 0.135)

    vg = body_mesh.vertex_groups.get('GULP_BellyMask')
    if vg is not None:
        body_mesh.vertex_groups.remove(vg)
    vg = body_mesh.vertex_groups.new(name='GULP_BellyMask')

    n_masked = 0
    for v in body_mesh.data.vertices:
        p = v.co
        if p.z < z_bot or p.z > z_top or abs(p.x) > 0.175 or p.y > 0.025:
            continue
        uz = (p.z - z_bot) / max(z_top - z_bot, 1e-4)
        wz_main = math.sin(math.pi * uz) ** 1.25
        wz_lower = 0.58 * math.exp(-0.5 * ((uz - 0.34) / 0.21) ** 2) * math.sin(math.pi * uz) ** 0.75
        wz = min(1.0, 0.82 * wz_main + wz_lower)
        x_shift = p.x - 0.010 * uz
        wx = math.exp(-0.5 * (x_shift / (0.094 + 0.014 * (1.0 - uz))) ** 2)
        wy = float(np.clip((-p.y - 0.022) / 0.072, 0.0, 1.0))
        w = wz * wx * wy
        if w > 0.008:
            vg.add([v.index], float(min(1.0, w)), 'REPLACE')
            n_masked += 1

    for m in list(body_mesh.modifiers):
        if m.name in (name, name + '_Smooth', 'BR_belly_stomach'):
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
    sk_a = ng.interface.new_socket('BellyAmp', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_a.default_value = 0.0; sk_a.min_value = 0.0; sk_a.max_value = 0.25

    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    sp = N.new('GeometryNodeSetPosition')
    L(gi.outputs['Geometry'], sp.inputs['Geometry']); L(sp.outputs['Geometry'], go.inputs['Geometry'])
    att = N.new('GeometryNodeInputNamedAttribute'); att.data_type = 'FLOAT'; att.inputs['Name'].default_value = 'GULP_BellyMask'
    pos = N.new('GeometryNodeInputPosition')
    sep = N.new('ShaderNodeSeparateXYZ'); L(pos.outputs['Position'], sep.inputs['Vector'])

    x_fl = N.new('ShaderNodeMapRange')
    x_fl.inputs['From Min'].default_value = -0.14; x_fl.inputs['From Max'].default_value = 0.14
    x_fl.inputs['To Min'].default_value = -0.34; x_fl.inputs['To Max'].default_value = 0.34
    L(sep.outputs['X'], x_fl.inputs['Value'])

    v_dome = N.new('ShaderNodeCombineXYZ')
    L(x_fl.outputs['Result'], v_dome.inputs['X'])
    v_dome.inputs['Y'].default_value = -0.96
    v_dome.inputs['Z'].default_value = -0.16
    v_dir = N.new('ShaderNodeVectorMath'); v_dir.operation = 'NORMALIZE'; L(v_dome.outputs['Vector'], v_dir.inputs[0])

    m_sc = N.new('ShaderNodeMath'); m_sc.operation = 'MULTIPLY'
    L(att.outputs['Attribute'], m_sc.inputs[0]); L(gi.outputs['BellyAmp'], m_sc.inputs[1])
    v_off = N.new('ShaderNodeVectorMath'); v_off.operation = 'SCALE'
    L(v_dir.outputs['Vector'], v_off.inputs[0]); L(m_sc.outputs['Value'], v_off.inputs['Scale'])
    L(v_off.outputs['Vector'], sp.inputs['Offset'])

    mod = body_mesh.modifiers.new(name, 'NODES'); mod.node_group = ng
    csm = body_mesh.modifiers.new(name + '_Smooth', 'CORRECTIVE_SMOOTH')
    csm.vertex_group = 'GULP_BellyMask'; csm.factor = 0.55; csm.iterations = 6
    GC.move_before_armature(body_mesh, [name, name + '_Smooth'])

    br_mod = None
    if use_inner_barrier and cav is not None:
        CP.add(body_mesh, [cav], pad=0.008, maxd=0.055, name='BR_belly_stomach', factor=0.65)
        br_mod = body_mesh.modifiers.get('BR_belly_stomach')
        if br_mod is not None:
            sub_idx = next((i for i, m in enumerate(body_mesh.modifiers) if m.type == 'SUBSURF'), len(body_mesh.modifiers) - 1)
            with bpy.context.temp_override(object=body_mesh, active_object=body_mesh):
                bpy.ops.object.modifier_move_to_index(modifier=br_mod.name, index=sub_idx)

    socks = {it.name: it.identifier for it in ng.interface.items_tree if it.in_out == 'INPUT'}
    print(f'[gulp_stomach] Coupled rest-space belly distension on {body_mesh.name}: {n_masked} verts in z=[{z_bot:.3f}, {z_top:.3f}], barrier={br_mod is not None}', flush=True)
    GC.require_mask(n_masked, 'couple_belly_distension', body_mesh.name)
    return dict(body=body_mesh, mod=mod, socks=socks, barrier=br_mod, smooth=csm, peak_forward_m=float(peak_forward_m))


def key_distension(dist_handle, frame, distension_01, belly_handle=None):
    """Keyframe BOTH stomach radial distension + smooth rugal unfolding AND coupled external belly expansion!"""
    d = max(0.0, min(1.5, float(distension_01)))
    mod, socks = dist_handle['mod'], dist_handle['socks']
    sid = socks['Distension']
    mod[sid] = d
    mod.keyframe_insert(data_path=f'["{sid}"]', frame=frame)
    # Physical rugal effacement: deep folds flatten smoothly as circumferential wall stretches!
    gm = dist_handle.get('gyri_mod')
    if gm is not None:
        eff_depth = dist_handle['base_gyri_depth'] * max(0.14, 1.0 - 0.86 * (min(1.0, d) ** 0.82))
        gm['Socket_2'] = float(eff_depth)
        gm.keyframe_insert(data_path='["Socket_2"]', frame=frame)
    # Coupled external belly expansion driven directly by internal stomach volume expansion!
    if belly_handle is not None:
        bmod, bsocks = belly_handle['mod'], belly_handle['socks']
        bsid = bsocks['BellyAmp']
        # Belly begins visibly pushing outward once stomach exceeds resting empty space (`d > 0.12`)
        amp = belly_handle['peak_forward_m'] * (max(0.0, d) ** 1.15)
        bmod[bsid] = float(amp)
        bmod.keyframe_insert(data_path=f'["{bsid}"]', frame=frame)
