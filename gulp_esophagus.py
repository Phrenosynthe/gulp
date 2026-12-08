"""gulp_esophagus.py -- Gulp v3 Rig-Anchored Pharynx + Tracheal Vestibule & Plump Epiglottis
+ Slow Rhythmic Concentric-Ring Hydrostatic Peristaltic Esophagus + High-Res Vascular Mucosa Texture
+ Pyloric-Style Cardia Sphincter + Coupled Pinch-Free Neck Bulge (Blender 5.1+ — Gemini 4 Neon, Dec 1, 2026).

Upgrades in v3:
  1. SLOW, RHYTHMIC ZERO-GRAVITY PERISTALSIS:
     Tuned to true physiological transit speed (~4.5 cm/s, never faster than gravity!) with clear
     rhythmic hydrostatic pulsing waves milking the bolus segment by segment down the esophagus.
  2. HIGH-RES 1024x1024 VASCULAR ESOPHAGEAL MUCOSA TEXTURES (seamless, packed):
     Stratified squamous pale-rose mucosa with branching longitudinal/anastomosing submucosal
     capillary trees, palisade venules approaching the cardia Z-line, and micro-wet bump map.
  3. ANATOMICAL ANTERIOR TRACHEAL VESTIBULE + PLUMP MUCOSAL EPIGLOTTIS:
     Short illustrative laryngeal/tracheal inlet branching off the anterior hypopharynx ahead of
     the UES, covered by a soft plump mucosal-rolled horseshoe epiglottis anchored to the anterior
     vestibule rim (folding down OVER the tracheal opening, not floating inside the esophagus!).
  4. RIG ANCHORING (`anchor_to_rig`) + COUPLED EXTERNAL NECK BULGE (`couple_neck_bulge`):
     Anchors the entire digestive tract directly to a character rig bone (e.g. `chest-1`) AND
     drives a smooth C2 clavicle-tapered external throat lump on the character's neck skin directly
     from the live pharynx/upper-esophagus bolus bulge — permanently eliminating neck-base pinching!
"""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler

import gulp_common as GC   # puts the Gulp folder on sys.path

import gulp_contact_push as CP


# ---------------------------------------------------------------------------
# 1. FULL PHARYNX -> UES -> ESOPHAGUS -> CARDIA SPHINCTER CENTERLINE
# ---------------------------------------------------------------------------
def tract_spine(s, mouth_exit=(0.0, -0.035, 1.504), cardia_pt=(0.0, 0.008, 1.225)):
    """Smooth continuous centerline from back of oral cavity (s=0) through wide pharynx chamber
    (s=0..0.22), UES (s=0.24), thoracic esophagus (s=0.24..0.88), to pyloric-style LES/cardia
    sphincter (s=0.88..1.00) docked into the stomach."""
    s = np.asarray(s, dtype=np.float64)
    p_m = np.array(mouth_exit, dtype=np.float64)
    p_c = np.array(cardia_pt, dtype=np.float64)
    dz = p_m[2] - p_c[2]

    p0 = p_m
    p1 = np.array([p_m[0], p_m[1] + 0.036, p_m[2] - 0.008])      # posterior oropharynx bend
    p2 = np.array([p_c[0], p_m[1] + 0.044, p_m[2] - 0.28 * dz])  # upper thoracic spine alignment
    p3 = np.array([p_c[0], p_c[1] + 0.010, p_c[2] + 0.16 * dz])  # lower thoracic anterior curve
    p4 = p_c                                                      # LES / cardia sphincter into stomach

    u = 1.0 - s
    C = ((u**4)[:, None] * p0
         + (4.0 * u**3 * s)[:, None] * p1
         + (6.0 * u**2 * s**2)[:, None] * p2
         + (4.0 * u * s**3)[:, None] * p3
         + (s**4)[:, None] * p4)

    dC = (4.0 * (u**3)[:, None] * (p1 - p0)
          + 12.0 * (u**2 * s)[:, None] * (p2 - p1)
          + 12.0 * (u * s**2)[:, None] * (p3 - p2)
          + 4.0 * (s**3)[:, None] * (p4 - p3))
    T = dC / np.maximum(np.linalg.norm(dC, axis=1, keepdims=True), 1e-8)

    x_ref = np.array([1.0, 0.0, 0.0])
    B_ap = np.cross(x_ref[None, :], T)
    B_ap = B_ap / np.maximum(np.linalg.norm(B_ap, axis=1, keepdims=True), 1e-8)
    N_lat = np.cross(T, B_ap)
    N_lat = N_lat / np.maximum(np.linalg.norm(N_lat, axis=1, keepdims=True), 1e-8)
    return C, T, N_lat, B_ap


def tract_rest_radii(s, scale=1.0):
    """Anatomical cross-section radii (rx_lat, ry_ap) along s in [0, 1]."""
    s = np.asarray(s, dtype=np.float64)
    ph_w = 1.0 / (1.0 + np.exp((s - 0.21) / 0.022))
    rx_eso = 0.0108 * scale
    ry_eso = 0.0102 * scale
    rx = rx_eso + (0.0092 * scale) * ph_w
    ry = ry_eso + (0.0052 * scale) * ph_w

    rim_flare = 0.0045 * scale * np.exp(-((1.0 - s) / 0.032) ** 2)
    sph_pinch = 0.0018 * scale * np.exp(-((s - 0.915) / 0.026) ** 2)
    return rx + rim_flare - sph_pinch, ry + rim_flare - sph_pinch


# ---------------------------------------------------------------------------
# 2. SLOW, RHYTHMIC ZERO-GRAVITY FRICTION + HYDROSTATIC PERISTALSIS SOLVER
# ---------------------------------------------------------------------------
def simulate_peristaltic_bolus(n_frames=320, fps=30.0, f_enter_pharynx=45, r_bolus=0.0064, scale=1.0,
                               hang_s=GC.ESO_HANG_S, pharynx_s=GC.ESO_PHARYNX_S, transit_s=GC.ESO_TRANSIT_S,
                               surges=5, neck_bulge_cap=0.012,
                               mouth_exit=(0.0, -0.035, 1.504), cardia_pt=(0.0, 0.008, 1.225)):
    """Where the bolus is in the tract on every frame, as a schedule (editor's pass, Dec 6 2026; replaces Neon's
    friction solver, whose friction had no effect and whose bolus stalled for good after small setting changes).

    Three timings, in seconds, are the whole story:
      hang_s     it sits at the back of the mouth / top of the pharynx before the swallow reflex (s 0.02 -> 0.14)
      pharynx_s  the reflex: pharynx to the upper sphincter (s 0.14 -> 0.26), quick
      transit_s  down the esophagus to the cardia and through it (s 0.26 -> 1.03), in `surges` peristaltic pushes
                 (it always moves forward; each push is a speed-up, never a stop)
    Arrival in the stomach is f_enter_pharynx / fps + hang_s + pharynx_s + transit_s. The neck bulge it reports follows the
    bolus size but is capped at neck_bulge_cap * scale (metres; a neck is only ~10 cm deep). Returns the same dict as
    before: s, v, wave_pos, wave_amp, epiglottis, sphincter_open, neck_bulge_z, neck_bulge_amp, stats.
    """
    s_dense = np.linspace(0.0, 1.0, 400)
    C_d, _, _, _ = tract_spine(s_dense, mouth_exit=mouth_exit, cardia_pt=cardia_pt)
    L_tract = float(np.sum(np.linalg.norm(np.diff(C_d, axis=0), axis=1)))
    t_enter = (f_enter_pharynx - 1) / float(fps)
    t1, t2, t3 = t_enter + hang_s, t_enter + hang_s + pharynx_s, t_enter + hang_s + pharynx_s + transit_s
    k = max(1, int(surges)); a = 0.85                       # surge depth (<1 keeps the bolus moving forward)

    def s_at(t):
        if t < t_enter: return 0.02
        if t < t1: return 0.02 + 0.12 * ((t - t_enter) / max(hang_s, 1e-6)) ** 2      # creeps back, then the reflex catches it
        if t < t2: return 0.14 + 0.12 * (t - t1) / max(pharynx_s, 1e-6)
        if t < t3:
            u = (t - t2) / max(transit_s, 1e-6); u = u - a * math.sin(2.0 * math.pi * k * u) / (2.0 * math.pi * k)
            return 0.26 + 0.77 * u
        return min(1.10, 1.03 + 0.02 * (t - t3))            # settling into the stomach

    T = np.arange(n_frames) / float(fps)
    s_hist = np.array([s_at(t) for t in T]); v_hist = np.gradient(s_hist) * fps * L_tract
    in_eso = (T >= t2) & (T < t3)
    ph = np.where(in_eso, (T - t2) / max(transit_s, 1e-6) * k, 0.0)
    wamp_hist = np.where(in_eso, 0.85 * (0.7 + 0.3 * np.sin(np.pi * (ph % 1.0))), 0.0)
    wpos_hist = np.where(in_eso, s_hist - 0.05, -0.30)
    epi_hist = np.where((T >= t_enter) & (s_hist < 0.38), np.exp(-0.5 * ((s_hist - 0.165) / 0.085) ** 2), 0.0)
    sph_hist = np.where(s_hist < 1.15, np.exp(-0.5 * ((s_hist - 0.94) / 0.052) ** 2), 0.0)
    bulge_z_hist = np.empty(n_frames); bulge_amp_hist = np.zeros(n_frames)
    for fr in range(n_frames):
        s_cl = float(np.clip(s_hist[fr], 0.0, 1.0))
        C_now, _, _, _ = tract_spine(np.array([s_cl]), mouth_exit=mouth_exit, cardia_pt=cardia_pt); bulge_z_hist[fr] = float(C_now[0, 2])
        if T[fr] >= t_enter and 0.05 < s_hist[fr] < 0.57:   # pharynx and the neck part of the esophagus only
            win = math.sin(math.pi * (s_hist[fr] - 0.05) / 0.52) ** 1.35
            rx_n, ry_n = tract_rest_radii(np.array([s_cl]), scale=scale)
            r_collapsed = 0.5 * (float(rx_n[0]) + float(ry_n[0])) * 0.64
            amp = max(0.0045 * scale, max(0.0, (r_bolus + 0.0028 * scale) - r_collapsed) * 1.45)
            bulge_amp_hist[fr] = win * min(amp, neck_bulge_cap * scale)
    ker = np.array([0.12, 0.22, 0.32, 0.22, 0.12])
    epi_hist = np.convolve(np.pad(epi_hist, 2, mode='edge'), ker, 'valid')
    sph_hist = np.convolve(np.pad(sph_hist, 2, mode='edge'), ker, 'valid')
    bulge_amp_hist = np.convolve(np.pad(bulge_amp_hist, 2, mode='edge'), ker, 'valid')
    stats = dict(L_tract_cm=round(L_tract * 100.0, 2), t_enter_s=round(t_enter, 3), t_reflex_s=round(t1, 3), t_ues_s=round(t2, 3),
                 t_arrive_s=round(t3, 3), eso_transit_s=round(float(hang_s + pharynx_s + transit_s), 3),
                 entered_stomach=bool(s_hist[-1] >= 1.03), s_final=round(float(s_hist[-1]), 3),
                 neck_bulge_max_mm=round(float(bulge_amp_hist.max()) * 1000.0, 1))
    print(f'[gulp_esophagus] bolus schedule: {stats}', flush=True)
    return dict(s=s_hist, v=v_hist, wave_pos=wpos_hist, wave_amp=wamp_hist, epiglottis=epi_hist, sphincter_open=sph_hist,
                neck_bulge_z=bulge_z_hist, neck_bulge_amp=bulge_amp_hist, stats=stats)


# ---------------------------------------------------------------------------
# 3. HIGH-RES 1024x1024 VASCULAR ESOPHAGEAL MUCOSA TEXTURE GENERATOR (PACKED!)
# ---------------------------------------------------------------------------
def generate_esophageal_vascular_textures(size=1024, seed=73):
    """Synthesize & pack seamless 1024x1024 stratified squamous esophageal mucosa color + micro-bump maps
    featuring delicate pale-rose mucosal translucency + realistic longitudinal branching submucosal
    venules, palisade vessels, and fine anastomosing crimson capillary webs."""
    cname, bname = 'GULP_EsoV3_Vascular_Col', 'GULP_EsoV3_Vascular_Bmp'
    if cname in bpy.data.images and bname in bpy.data.images:
        return bpy.data.images[cname], bpy.data.images[bname]

    rng = np.random.default_rng(seed)
    N = size
    # Multi-scale periodic tileable pink mucosal mottling via FFT
    ky = np.fft.fftfreq(N)[:, None] * N
    kx = np.fft.fftfreq(N)[None, :] * N
    kr = np.sqrt(kx * kx + ky * ky) + 1e-6

    def fbm_periodic(power=1.8, lo=2.0, hi=90.0):
        ph = rng.uniform(0.0, 2.0 * np.pi, (N, N))
        amp = (kr ** (-power)) * ((kr >= lo) & (kr <= hi))
        fld = np.fft.ifft2(amp * np.exp(1j * ph)).real
        fld = (fld - fld.min()) / max(fld.max() - fld.min(), 1e-8)
        return fld

    base_mottle = fbm_periodic(1.6, 2.0, 32.0)
    micro_tex = fbm_periodic(1.3, 18.0, 140.0)

    # Hierarchical branching longitudinal submucosal venules & capillaries (domain-warped periodic SDF!)
    vessels = np.zeros((N, N), dtype=np.float32)
    cap_fine = np.zeros((N, N), dtype=np.float32)

    def draw_vessel(buf, x0, y0, ang, length, width, depth, max_d):
        x, y, a = x0, y0, ang
        steps = max(8, int(length))
        for st in range(steps):
            # Longitudinal bias (esophageal palisade & submucosal vessels run mostly vertically along s!)
            a += rng.normal(0.0, 0.075) + 0.04 * math.sin(a - math.pi * 0.5)
            x = (x + math.cos(a) * 1.15) % N
            y = (y + math.sin(a) * 1.15) % N
            w_now = width * (1.0 - 0.55 * (st / float(steps)))
            rad = max(1, int(math.ceil(w_now * 1.8)))
            ix, iy = int(x), int(y)
            for dy in range(-rad, rad + 1):
                yy = (iy + dy) % N
                for dx in range(-rad, rad + 1):
                    d2 = dx * dx + dy * dy
                    val = math.exp(-d2 / max(0.35, w_now * w_now))
                    xx = (ix + dx) % N
                    if val > buf[yy, xx]:
                        buf[yy, xx] = val
            # Murray's Law branching forks
            if depth < max_d and st > 8 and st < steps - 8 and rng.random() < 0.042:
                side = 1.0 if rng.random() < 0.5 else -1.0
                b_ang = a + side * rng.uniform(0.32, 0.68)
                draw_vessel(buf, x, y, b_ang, length * rng.uniform(0.45, 0.72), w_now * 0.68, depth + 1, max_d)

    # 28 primary branching longitudinal venules (smooth submucosal vascular network)
    for _ in range(28):
        draw_vessel(vessels, rng.uniform(0, N), rng.uniform(0, N),
                    math.pi * 0.5 + rng.uniform(-0.35, 0.35),
                    rng.uniform(140, 280), rng.uniform(1.6, 2.8), 0, 2)
    # 75 fine delicate anastomosing surface capillaries
    for _ in range(75):
        draw_vessel(cap_fine, rng.uniform(0, N), rng.uniform(0, N),
                    rng.uniform(0, 2.0 * math.pi),
                    rng.uniform(45, 110), rng.uniform(0.75, 1.35), 0, 1)

    # Compose realistic endoscopic esophageal squamous mucosa palette (pale luminous salmon-pink + crisp red vasculature!)
    r = 0.76 + 0.10 * base_mottle - 0.04 * micro_tex
    g = 0.38 + 0.11 * base_mottle - 0.03 * micro_tex
    b = 0.40 + 0.09 * base_mottle - 0.02 * micro_tex

    # Deep crimson-burgundy submucosal venules & bright fine crimson capillaries
    v1 = np.clip(vessels * 0.72, 0.0, 0.85)
    v2 = np.clip(cap_fine * 0.55, 0.0, 0.70)
    r = r * (1.0 - v1 * 0.42) + 0.48 * (v1 * 0.42)
    g = g * (1.0 - v1 * 0.78) + 0.05 * (v1 * 0.78)
    b = b * (1.0 - v1 * 0.72) + 0.08 * (v1 * 0.72)

    r = r * (1.0 - v2 * 0.25) + 0.62 * (v2 * 0.25)
    g = g * (1.0 - v2 * 0.65) + 0.07 * (v2 * 0.65)
    b = b * (1.0 - v2 * 0.62) + 0.09 * (v2 * 0.62)

    rgba = np.ones((N, N, 4), dtype=np.float32)
    rgba[:, :, 0] = np.clip(r, 0.0, 1.0)
    rgba[:, :, 1] = np.clip(g, 0.0, 1.0)
    rgba[:, :, 2] = np.clip(b, 0.0, 1.0)

    # Micro-wet bump map (gentle raised venules + delicate mucosal grain)
    bmp_h = np.clip(0.45 + 0.28 * micro_tex + 0.22 * vessels + 0.10 * cap_fine, 0.0, 1.0)
    rgba_b = np.ones((N, N, 4), dtype=np.float32)
    rgba_b[:, :, 0] = bmp_h; rgba_b[:, :, 1] = bmp_h; rgba_b[:, :, 2] = bmp_h

    img_c = bpy.data.images.new(cname, width=N, height=N, alpha=False)
    img_c.pixels.foreach_set(rgba.ravel())
    img_c.pack()

    img_b = bpy.data.images.new(bname, width=N, height=N, alpha=False)
    img_b.colorspace_settings.name = 'Non-Color'
    img_b.pixels.foreach_set(rgba_b.ravel())
    img_b.pack()
    print(f'[gulp_esophagus] Synthesized & packed {N}x{N} vascular esophageal mucosa textures', flush=True)
    return img_c, img_b


# ---------------------------------------------------------------------------
# 4. WATERTIGHT DOUBLE-WALLED PHARYNX + CONCENTRIC-RING ESOPHAGUS + SPHINCTER
# ---------------------------------------------------------------------------
def build_doublewall_esophagus_mesh(name='GULP_Esophagus',
                                    mouth_exit=(0.0, -0.035, 1.504),
                                    cardia_pt=(0.0, 0.008, 1.225),
                                    scale=1.0, ns=88, nr=40, sc=None):
    sc = sc or bpy.context.scene
    s_grid = np.linspace(0.0, 1.0, ns + 1)
    C_s, T_s, N_s, B_s = tract_spine(s_grid, mouth_exit=mouth_exit, cardia_pt=cardia_pt)
    rx_s, ry_s = tract_rest_radii(s_grid, scale=scale)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new('UVMap')
    in_rings, out_rings = [], []
    s_list, th_list, r0_list, rad_list, is_in_list, sph_list = [], [], [], [], [], []

    base_wall = 0.0042 * scale
    for is_inner in (1.0, 0.0):
        rings = in_rings if is_inner > 0.5 else out_rings
        for j in range(ns + 1):
            sv = float(s_grid[j])
            sph_w = float(math.exp(-0.5 * ((sv - 0.925) / 0.045) ** 2))
            wt = base_wall * (1.0 + 1.25 * sph_w)
            rxj = float(rx_s[j]) + (0.0 if is_inner > 0.5 else wt)
            ryj = float(ry_s[j]) + (0.0 if is_inner > 0.5 else wt)
            ring = []
            for i in range(nr):
                th = 2.0 * math.pi * i / nr
                rad_v = N_s[j] * (rxj * math.cos(th)) + B_s[j] * (ryj * math.sin(th))
                r_mag = float(np.linalg.norm(rad_v))
                rad_u = rad_v / max(r_mag, 1e-8)
                pt = C_s[j] + rad_v
                ring.append(bm.verts.new(tuple(pt)))
                s_list.append(sv); th_list.append(th); r0_list.append(r_mag)
                rad_list.append(rad_u); is_in_list.append(is_inner); sph_list.append(sph_w)
            rings.append(ring)

    # Inner mucosal faces with clean tileable cylindrical UVs (u = theta/2pi, v = s*3.5)
    for j in range(ns):
        v0, v1 = float(s_grid[j]) * 3.5, float(s_grid[j + 1]) * 3.5
        for i in range(nr):
            ni = (i + 1) % nr
            u0, u1 = i / float(nr), (i + 1) / float(nr)
            f = bm.faces.new((in_rings[j][i], in_rings[j][ni], in_rings[j + 1][ni], in_rings[j + 1][i]))
            f.material_index = 0; f.smooth = True
            for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uv

    for j in range(ns):
        v0, v1 = float(s_grid[j]) * 3.5, float(s_grid[j + 1]) * 3.5
        for i in range(nr):
            ni = (i + 1) % nr
            u0, u1 = i / float(nr), (i + 1) / float(nr)
            f = bm.faces.new((out_rings[j][i], out_rings[j + 1][i], out_rings[j + 1][ni], out_rings[j][ni]))
            f.material_index = 1; f.smooth = True
            for lp, uv in zip(f.loops, ((u0, v0), (u0, v1), (u1, v1), (u1, v0))):
                lp[uv_layer].uv = uv

    for j, rev in ((0, False), (ns, True)):
        for i in range(nr):
            ni = (i + 1) % nr
            quad = (in_rings[j][i], out_rings[j][i], out_rings[j][ni], in_rings[j][ni])
            if rev: quad = quad[::-1]
            f = bm.faces.new(quad)
            f.material_index = 1; f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    non_man = sum(1 for e in bm.edges if len(e.link_faces) != 2)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free(); me.update()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)

    rad_arr = np.array(rad_list, dtype=np.float64)
    n_in = (ns + 1) * nr
    in_d = np.mean([Vector(me.vertices[i].normal).dot(Vector(rad_arr[i])) for i in range(0, n_in, 20)])
    out_d = np.mean([Vector(me.vertices[n_in + i].normal).dot(Vector(rad_arr[n_in + i])) for i in range(0, n_in, 20)])
    if out_d < 0:
        bm2 = bmesh.new(); bm2.from_mesh(me)
        bmesh.ops.reverse_faces(bm2, faces=bm2.faces)
        bm2.to_mesh(me); bm2.free(); me.update()
        in_d = np.mean([Vector(me.vertices[i].normal).dot(Vector(rad_arr[i])) for i in range(0, n_in, 20)])
        out_d = np.mean([Vector(me.vertices[n_in + i].normal).dot(Vector(rad_arr[n_in + i])) for i in range(0, n_in, 20)])

    s_arr = np.array(s_list, dtype=np.float32)
    th_arr = np.array(th_list, dtype=np.float32)
    r0_arr = np.array(r0_list, dtype=np.float32)
    is_in_arr = np.array(is_in_list, dtype=np.float32)
    sph_arr = np.array(sph_list, dtype=np.float32)
    taper = np.clip(s_arr / 0.04, 0.0, 1.0) * np.clip((1.0 - s_arr) / 0.03, 0.0, 1.0)
    taper = (taper * taper * (3.0 - 2.0 * taper)).astype(np.float32)
    eso_zone = ((1.0 / (1.0 + np.exp(-(s_arr - 0.23) / 0.025))) * (1.0 / (1.0 + np.exp((s_arr - 0.88) / 0.025)))).astype(np.float32)

    for nm, arr in (('eso_s', s_arr), ('eso_th', th_arr), ('eso_cos', np.cos(th_arr)),
                    ('eso_sin', np.sin(th_arr)), ('eso_r0', r0_arr), ('eso_is_inner', is_in_arr),
                    ('eso_taper', taper), ('eso_zone', eso_zone), ('eso_sph', sph_arr)):
        a = me.attributes.new(nm, 'FLOAT', 'POINT')
        a.data.foreach_set('value', arr.astype(np.float32))
    a_r = me.attributes.new('eso_rad', 'FLOAT_VECTOR', 'POINT')
    a_r.data.foreach_set('vector', rad_arr.astype(np.float32).ravel())

    ob.shape_key_add(name='Basis')
    print(f'[gulp_esophagus] Built watertight double-wall Pharynx+Esophagus+Sphincter: {len(me.vertices)} verts, '
          f'non_manifold={non_man}, n_in.rad={in_d:+.3f}, n_out.rad={out_d:+.3f}', flush=True)
    return ob, dict(s=s_arr, th=th_arr, is_inner=is_in_arr, taper=taper, eso_zone=eso_zone,
                    sph=sph_arr, mouth_exit=mouth_exit, cardia_pt=cardia_pt, scale=scale)


# ---------------------------------------------------------------------------
# 5. ANATOMICAL ANTERIOR TRACHEAL VESTIBULE STUB + PLUMP MUCOSAL EPIGLOTTIS
# ---------------------------------------------------------------------------
def build_tracheal_vestibule_and_epiglottis(mouth_exit=(0.0, -0.035, 1.504),
                                            cardia_pt=(0.0, 0.008, 1.225),
                                            scale=1.0, sc=None, mat_mucosa=None):
    """Build an illustrative short anterior laryngeal/tracheal vestibule branching off the anterior
    hypopharynx ahead of the UES + a plump, soft mucosal-covered horseshoe epiglottis anchored to
    the anterior rim of the tracheal vestibule (folds cleanly OVER the tracheal opening, NOT
    floating in the middle of the esophagus!)."""
    sc = sc or bpy.context.scene
    C, T, N_lat, B_ap = tract_spine(np.array([0.19]), mouth_exit=mouth_exit, cardia_pt=cardia_pt)
    rx, ry = tract_rest_radii(np.array([0.19]), scale=scale)
    ant_dir = B_ap[0] if B_ap[0][1] < 0 else -B_ap[0]

    # Place the short illustrative tracheal vestibule ANTERIOR to the hypopharynx/UES, tucked cleanly INSIDE the neck!
    vest_top = Vector(C[0] + ant_dir * (float(ry[0]) * 0.85)) + Vector((0.0, 0.005 * scale, -0.004 * scale))
    vest_len = 0.020 * scale
    r_trach = 0.0064 * scale
    w_trach = 0.0024 * scale

    # 1. Short anterior tracheal/laryngeal vestibule stub (thick rolled mucosal rim + dark shadowed glottic floor!)
    bm_t = bmesh.new()
    nr_t, nz_t = 28, 10
    in_r, out_r = [], []
    for iz in range(nz_t + 1):
        v = iz / float(nz_t)
        # Flared soft aryepiglottic rim at top (v=0), slight glottic taper downward
        fl = 1.0 + 0.25 * math.exp(-((v) / 0.25) ** 2)
        z_l = -v * vest_len
        y_l = -0.0025 * scale * v  # angled slightly anteriorly like real larynx/trachea!
        ir, or_ = [], []
        for i in range(nr_t):
            th = 2.0 * math.pi * i / nr_t
            ir.append(bm_t.verts.new((r_trach * fl * math.cos(th), y_l + r_trach * 0.85 * fl * math.sin(th), z_l)))
            or_.append(bm_t.verts.new(((r_trach * fl + w_trach) * math.cos(th), y_l + (r_trach * 0.85 * fl + w_trach) * math.sin(th), z_l)))
        in_r.append(ir); out_r.append(or_)
    for iz in range(nz_t):
        for i in range(nr_t):
            ni = (i + 1) % nr_t
            f1 = bm_t.faces.new((in_r[iz][i], in_r[iz][ni], in_r[iz + 1][ni], in_r[iz + 1][i])); f1.material_index = 0; f1.smooth = True
            f2 = bm_t.faces.new((out_r[iz][i], out_r[iz + 1][i], out_r[iz + 1][ni], out_r[iz][ni])); f2.material_index = 0; f2.smooth = True
    for iz, rev in ((0, False), (nz_t, True)):
        for i in range(nr_t):
            ni = (i + 1) % nr_t
            q = (in_r[iz][i], out_r[iz][i], out_r[iz][ni], in_r[iz][ni])
            if rev: q = q[::-1]
            f = bm_t.faces.new(q); f.material_index = 0; f.smooth = True
    # Dark glottic shadow floor cap at bottom of stub so airway reads cleanly as a dark open lumen!
    v_fl = bm_t.verts.new((0.0, -0.0025 * scale, -vest_len))
    for i in range(nr_t):
        ni = (i + 1) % nr_t
        f = bm_t.faces.new((in_r[nz_t][i], in_r[nz_t][ni], v_fl)); f.material_index = 1; f.smooth = True

    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
    me_t = bpy.data.meshes.new('GULP_Tracheal_Vestibule')
    bm_t.to_mesh(me_t); bm_t.free(); me_t.update()
    vest = bpy.data.objects.new('GULP_Tracheal_Vestibule', me_t)
    sc.collection.objects.link(vest)
    vest.location = vest_top

    mat_dark = bpy.data.materials.new('GULP_Trachea_DarkGlottis')
    mat_dark.use_nodes = True
    bs_d = mat_dark.node_tree.nodes.get('Principled BSDF')
    bs_d.inputs['Base Color'].default_value = (0.04, 0.012, 0.015, 1.0)
    bs_d.inputs['Roughness'].default_value = 0.65

    mat_v = mat_mucosa or bpy.data.materials.new('GULP_Vestibule_Mucosa')
    if mat_mucosa is None:
        mat_v.use_nodes = True
        b_v = mat_v.node_tree.nodes.get('Principled BSDF')
        b_v.inputs['Base Color'].default_value = (0.68, 0.30, 0.32, 1.0)
        b_v.inputs['Roughness'].default_value = 0.22; b_v.inputs['Coat Weight'].default_value = 0.9
    me_t.materials.append(mat_v)
    me_t.materials.append(mat_dark)
    sub_t = vest.modifiers.new('VestSubsurf', 'SUBSURF'); sub_t.levels = 1; sub_t.render_levels = 2

    # 2. Plump, soft mucosal-rolled horseshoe Epiglottis anchored right on the ANTERIOR rim of the tracheal vestibule!
    #    Stands upright along anterior rim at rest; folds smoothly down OVER the tracheal vestibule opening during swallow!
    epi_pivot = vest_top + Vector((0.0, -r_trach * 0.92, 0.0005 * scale))
    L_epi = 0.0165 * scale
    W_epi = 0.0155 * scale
    T_epi = 0.0038 * scale  # plump soft mucosal cushion thickness (NOT a thin sharp fingernail!)

    bm = bmesh.new()
    nz, nx = 14, 12
    grid_f, grid_b = [], []
    for iz in range(nz + 1):
        v = iz / float(nz)
        # Soft rounded horseshoe/omega contour with plump rolled superior mucosal border
        w_v = W_epi * (0.42 + 0.58 * math.sin(math.pi * (0.14 + 0.82 * v)) ** 0.65)
        # Plumper cushion thickness even near the rounded tip!
        t_v = T_epi * (0.68 + 0.32 * math.sin(math.pi * (0.1 + 0.85 * v)))
        y_arch = 0.0032 * scale * math.sin(math.pi * v * 0.92)
        row_f, row_b = [], []
        for ix in range(nx + 1):
            u = (ix / float(nx)) * 2.0 - 1.0
            x = u * w_v * 0.5
            # Natural horseshoe curvature wrapping around the tracheal vestibule rim
            cup = 0.0036 * scale * (u * u) * (0.35 + 0.65 * math.sin(math.pi * v))
            # Subtle median tubercle on posterior face
            tub = 0.0010 * scale * math.exp(-(u / 0.32) ** 2) * math.sin(math.pi * v)
            yc = y_arch + cup
            z = v * L_epi
            th_u = t_v * math.sqrt(max(0.22, 1.0 - 0.72 * u * u))
            row_f.append(bm.verts.new((x, yc - 0.5 * th_u, z)))
            row_b.append(bm.verts.new((x, yc + 0.5 * th_u + tub, z)))
        grid_f.append(row_f); grid_b.append(row_b)

    for iz in range(nz):
        for ix in range(nx):
            bm.faces.new((grid_f[iz][ix], grid_f[iz][ix + 1], grid_f[iz + 1][ix + 1], grid_f[iz + 1][ix]))
            bm.faces.new((grid_b[iz][ix], grid_b[iz + 1][ix], grid_b[iz + 1][ix + 1], grid_b[iz][ix + 1]))
    for iz in range(nz):
        bm.faces.new((grid_f[iz][0], grid_b[iz][0], grid_b[iz + 1][0], grid_f[iz + 1][0]))
        bm.faces.new((grid_f[iz][nx], grid_f[iz + 1][nx], grid_b[iz + 1][nx], grid_b[iz][nx]))
    for ix in range(nx):
        bm.faces.new((grid_f[0][ix], grid_b[0][ix], grid_b[0][ix + 1], grid_f[0][ix + 1]))
        bm.faces.new((grid_f[nz][ix], grid_f[nz][ix + 1], grid_b[nz][ix + 1], grid_b[nz][ix]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True

    me_e = bpy.data.meshes.new('GULP_Epiglottis')
    bm.to_mesh(me_e); bm.free(); me_e.update()
    epi = bpy.data.objects.new('GULP_Epiglottis', me_e)
    sc.collection.objects.link(epi)
    epi.location = epi_pivot
    epi.rotation_mode = 'XYZ'
    epi.rotation_euler = Euler((math.radians(-16.0), 0.0, 0.0), 'XYZ')  # upright anterior lid leaving trachea open at rest!

    # Warm soft mucosal pink-salmon matching pharynx (not a pale white fingernail!)
    mat_e = bpy.data.materials.get('GULP_Epiglottis_Mucosa') or bpy.data.materials.new('GULP_Epiglottis_Mucosa')
    mat_e.use_nodes = True
    bs = mat_e.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (0.76, 0.36, 0.35, 1.0)
    bs.inputs['Roughness'].default_value = 0.22
    bs.inputs['Subsurface Weight'].default_value = 0.48
    bs.inputs['Subsurface Scale'].default_value = 0.008
    bs.inputs['Subsurface Radius'].default_value = (1.0, 0.30, 0.25)
    bs.inputs['Coat Weight'].default_value = 0.95
    bs.inputs['Coat Roughness'].default_value = 0.035
    me_e.materials.append(mat_e)

    sub_e = epi.modifiers.new('EpiSubsurf', 'SUBSURF'); sub_e.levels = 2; sub_e.render_levels = 2
    return vest, epi


def key_epiglottis(epi, frame, fold_01=0.0):
    """Fold plump mucosal epiglottis smoothly over the anterior tracheal vestibule (-16 deg -> -96 deg)."""
    ang_deg = -16.0 - 80.0 * float(np.clip(fold_01, 0.0, 1.0))
    epi.rotation_euler = Euler((math.radians(ang_deg), 0.0, 0.0), 'XYZ')
    epi.keyframe_insert('rotation_euler', frame=frame)


# ---------------------------------------------------------------------------
# 6. HIGH-RES VASCULAR ESOPHAGEAL MUCOSA MATERIAL (USES PACKED 1024x1024 MAPS!)
# ---------------------------------------------------------------------------
def build_esophagus_materials(eso):
    img_col, img_bmp = generate_esophageal_vascular_textures(size=1024, seed=73)

    mat_in = bpy.data.materials.get('GULP_EsoV3_Mucosa_Vascular') or bpy.data.materials.new('GULP_EsoV3_Mucosa_Vascular')
    mat_in.use_nodes = True; nt = mat_in.node_tree; N, L = nt.nodes, nt.links.new
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    bsdf = N.new('ShaderNodeBsdfPrincipled')
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tc = N.new('ShaderNodeTexCoord')
    tex_c = N.new('ShaderNodeTexImage'); tex_c.image = img_col; tex_c.extension = 'REPEAT'
    L(tc.outputs['UV'], tex_c.inputs['Vector'])
    tex_b = N.new('ShaderNodeTexImage'); tex_b.image = img_bmp; tex_b.extension = 'REPEAT'
    L(tc.outputs['UV'], tex_b.inputs['Vector'])

    # Subtle ring-crest / trough shading + deeper red Z-line at cardia sphincter (s > 0.87)
    att_r = N.new('ShaderNodeAttribute'); att_r.attribute_name = 'eso_ring_hi'
    att_s = N.new('ShaderNodeAttribute'); att_s.attribute_name = 'eso_s'
    mr = N.new('ShaderNodeMapRange')
    mr.inputs['From Min'].default_value = -0.9; mr.inputs['From Max'].default_value = 0.9
    mr.inputs['To Min'].default_value = 0.72; mr.inputs['To Max'].default_value = 1.08; mr.clamp = True
    L(att_r.outputs['Fac'], mr.inputs['Value'])

    ring_tint = N.new('ShaderNodeMix'); ring_tint.data_type = 'RGBA'; ring_tint.blend_type = 'MULTIPLY'
    ring_tint.inputs['Factor'].default_value = 0.85
    L(tex_c.outputs['Color'], ring_tint.inputs['A'])
    comb_g = N.new('ShaderNodeCombineColor')
    L(mr.outputs['Result'], comb_g.inputs['Red'])
    L(mr.outputs['Result'], comb_g.inputs['Green'])
    L(mr.outputs['Result'], comb_g.inputs['Blue'])
    L(comb_g.outputs['Color'], ring_tint.inputs['B'])

    # Richer crimson gastric Z-line transition approaching cardia rosette
    z_mr = N.new('ShaderNodeMapRange'); z_mr.inputs['From Min'].default_value = 0.86; z_mr.inputs['From Max'].default_value = 0.98; z_mr.clamp = True
    L(att_s.outputs['Fac'], z_mr.inputs['Value'])
    zmix = N.new('ShaderNodeMix'); zmix.data_type = 'RGBA'; zmix.blend_type = 'MULTIPLY'
    zmix.inputs['B'].default_value = (0.76, 0.38, 0.38, 1.0)
    L(z_mr.outputs['Result'], zmix.inputs['Factor']); L(ring_tint.outputs['Result'], zmix.inputs['A'])
    L(zmix.outputs['Result'], bsdf.inputs['Base Color'])

    bsdf.inputs['Roughness'].default_value = 0.17
    bsdf.inputs['Subsurface Weight'].default_value = 0.36
    bsdf.inputs['Subsurface Scale'].default_value = 0.006
    bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.32, 0.28)
    bsdf.inputs['Coat Weight'].default_value = 1.0
    bsdf.inputs['Coat Roughness'].default_value = 0.025

    bmp = N.new('ShaderNodeBump'); bmp.inputs['Strength'].default_value = 0.22; bmp.inputs['Distance'].default_value = 0.0010
    L(tex_b.outputs['Color'], bmp.inputs['Height']); L(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    mat_out = bpy.data.materials.get('GULP_EsoV3_Muscularis_Outer') or bpy.data.materials.new('GULP_EsoV3_Muscularis_Outer')
    mat_out.use_nodes = True
    b2 = mat_out.node_tree.nodes.get('Principled BSDF')
    b2.inputs['Base Color'].default_value = (0.58, 0.23, 0.24, 1.0)
    b2.inputs['Roughness'].default_value = 0.26
    b2.inputs['Coat Weight'].default_value = 0.85; b2.inputs['Coat Roughness'].default_value = 0.05
    b2.inputs['Subsurface Weight'].default_value = 0.30; b2.inputs['Subsurface Scale'].default_value = 0.007

    eso.data.materials.clear()
    eso.data.materials.append(mat_in)
    eso.data.materials.append(mat_out)
    ii = np.zeros(len(eso.data.vertices), dtype=np.float32)
    eso.data.attributes['eso_is_inner'].data.foreach_get('value', ii)
    for p in eso.data.polygons:
        p.material_index = 0 if (sum(ii[vi] for vi in p.vertices) / len(p.vertices)) > 0.5 else 1
    eso.data.update()
    return mat_in, mat_out


# ---------------------------------------------------------------------------
# 7. RIG ANCHORING + PHYSICALLY COUPLED PINCH-FREE EXTERNAL NECK SWALLOW BULGE
# ---------------------------------------------------------------------------
def anchor_to_rig(rig, tract_objs, bone_name='chest-1', sc=None):
    """Anchor the entire internal digestive tract (pharynx, tracheal vestibule, epiglottis,
    esophagus, stomach) cleanly to a specific bone on the character rig via `GULP_Tract_Anchor_<rig>`."""
    sc = sc or bpy.context.scene
    if bone_name not in rig.data.bones:
        for cand in GC.expand_bone_names(('chest-1', 'chest', 'spine4(drv)', 'spine3(drv)', 'neck', 'head')):
            if cand in rig.data.bones:
                bone_name = cand
                break
        else:
            raise ValueError(f'[gulp_esophagus] anchor_to_rig: {rig.name} has none of the bones chest-1, chest, spine4(drv), spine3(drv), neck, head')
    an_name = 'GULP_Tract_Anchor_' + rig.name           # one anchor per character (a shared name let a second rig steal the first one's tract)
    anc = bpy.data.objects.get(an_name)
    if anc is None:
        anc = bpy.data.objects.new(an_name, None)
        anc.empty_display_type = 'ARROWS'; anc.empty_display_size = 0.03
        sc.collection.objects.link(anc)
    pb = rig.pose.bones[bone_name]
    b_world = rig.matrix_world @ pb.matrix
    anc.parent = rig
    anc.parent_type = 'BONE'
    anc.parent_bone = bone_name
    anc.matrix_parent_inverse = (rig.matrix_world @ rig.data.bones[bone_name].matrix_local).inverted()
    anc.matrix_world = b_world
    bpy.context.view_layer.update()

    anc_inv = anc.matrix_world.inverted()
    for o in tract_objs:
        if o is None: continue
        mw = o.matrix_world.copy()
        o.parent = anc
        o.matrix_parent_inverse = anc_inv
        o.matrix_world = mw
    print(f'[gulp_esophagus] Anchored {len([o for o in tract_objs if o])} tract objects to {rig.name}::{bone_name}', flush=True)
    return anc


def couple_neck_bulge(body_mesh, rig, sim, f_start=1, bulge_gain=1.65,
                      z_clavicle=None, z_chin=None):
    """Link the live pharynx/upper-esophagus descending bulge directly to the character's external
    anterior neck skin via a rest-space C2 clavicle-tapered Geometry Nodes swell + Corrective Smooth
    placed BEFORE the Armature modifier so it works at ANY location, rotation, scale, or pose!"""
    rig = GC.find_rig(body_mesh, rig)
    r2b = GC.rig_to_body_rest_matrix(body_mesh, rig)
    rig_scale = float(sum(abs(x) for x in rig.matrix_world.to_scale()) / 3.0) if rig is not None else 1.0
    rig_scale = max(rig_scale, 1e-3)

    # Auto-detect clavicle base, chin/hyoid, mouth exit & cardia in `body_mesh` LOCAL REST SPACE!
    if z_clavicle is None:
        if rig is not None:
            cl_bs = [rig.data.bones[n] for n in GC.expand_bone_names(('clavicle.L', 'clavicle.R')) if n in rig.data.bones]
            if cl_bs:
                z_clavicle = float(np.mean([(r2b @ b.head_local).z for b in cl_bs]))
            else:
                z_clavicle = float(GC.rest_bone_tail_in_body(body_mesh, rig, ('chest-1', 'chest', 'spine'), (0, 0, 1.348)).z) - 0.012
        else:
            z_clavicle = 1.348
    if z_chin is None:
        hd_pt = GC.rest_bone_head_in_body(body_mesh, rig, ('head', 'neck-1', 'neck'), (0.0, 0.0, 1.510))
        z_chin = float(hd_pt.z) - 0.042

    z_mouth_rest = float(GC.rest_bone_head_in_body(body_mesh, rig, ('head',), (0.0, 0.0, 1.510)).z) - 0.006
    z_cardia_rest = float(GC.rest_bone_head_in_body(body_mesh, rig, ('chest-1', 'chest', 'spine'), (0.0, 0.0, 1.200)).z) + 0.025
    neck_x0 = float(GC.rest_bone_head_in_body(body_mesh, rig, ('neck', 'head'), (0.0, 0.0, 1.40)).x)
    neck_y0 = float(GC.rest_bone_head_in_body(body_mesh, rig, ('neck', 'head'), (0.0, 0.0, 1.40)).y)

    z_lo = z_clavicle + 0.012  # smoothly 0.0 above clavicles -> ZERO base-of-neck pinch/balloon!
    z_hi = z_chin + 0.008

    # Build smooth anatomical anterior-throat vertex group `GULP_NeckMask` in REST SPACE (`v.co`)!
    if 'GULP_NeckMask' in body_mesh.vertex_groups:
        body_mesh.vertex_groups.remove(body_mesh.vertex_groups['GULP_NeckMask'])
    vg = body_mesh.vertex_groups.new(name='GULP_NeckMask')
    n_masked = 0
    for v in body_mesh.data.vertices:
        p = v.co
        dx = p.x - neck_x0
        dy = p.y - neck_y0
        if p.z < z_lo or p.z > z_hi or abs(dx) > 0.058 or dy > 0.015:
            continue
        uz = (p.z - z_lo) / max(z_hi - z_lo, 1e-4)
        wz = math.sin(math.pi * uz) ** 1.5
        wx = math.exp(-0.5 * (dx / 0.032) ** 2)
        wy = float(np.clip((-dy - 0.005) / 0.032, 0.0, 1.0))
        w = wz * wx * wy
        if w > 0.01:
            vg.add([v.index], float(w), 'REPLACE')
            n_masked += 1

    # Remove any previous modifiers cleanly & reuse node group by name (no `.001` leaks!)
    for mn in ('GULP_Neck_SwallowBulge', 'GULP_Neck_Smooth'):
        if mn in body_mesh.modifiers:
            body_mesh.modifiers.remove(body_mesh.modifiers[mn])
    ng_name = f'GULP_Neck_SwallowBulge_{body_mesh.name}'
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        ng.nodes.clear(); ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(ng_name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    sk_z = ng.interface.new_socket('BulgeZ', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_z.default_value = 0.5 * (z_lo + z_hi)
    sk_a = ng.interface.new_socket('BulgeAmp', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_a.default_value = 0.0
    sk_s = ng.interface.new_socket('SigmaZ', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_s.default_value = 0.024

    N_, L_ = ng.nodes, ng.links.new
    gi, go = N_.new('NodeGroupInput'), N_.new('NodeGroupOutput')
    def fm(op, a, b=None):
        n = N_.new('ShaderNodeMath'); n.operation = op
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = float(x)
            else: L_(x, n.inputs[i])
        return n.outputs[0]

    pos = N_.new('GeometryNodeInputPosition').outputs['Position']
    nrm = N_.new('GeometryNodeInputNormal').outputs['Normal']
    sep = N_.new('ShaderNodeSeparateXYZ'); L_(pos, sep.inputs['Vector'])
    att_m = N_.new('GeometryNodeInputNamedAttribute'); att_m.data_type = 'FLOAT'; att_m.inputs['Name'].default_value = 'GULP_NeckMask'

    dz_n = fm('DIVIDE', fm('SUBTRACT', sep.outputs['Z'], gi.outputs['BulgeZ']), gi.outputs['SigmaZ'])
    g_z = fm('EXPONENT', fm('MULTIPLY', -0.5, fm('MULTIPLY', dz_n, dz_n)))
    disp = fm('MULTIPLY', fm('MULTIPLY', g_z, att_m.outputs['Attribute']), gi.outputs['BulgeAmp'])

    off = N_.new('ShaderNodeVectorMath'); off.operation = 'SCALE'
    L_(nrm, off.inputs[0]); L_(disp, off.inputs['Scale'])
    sp = N_.new('GeometryNodeSetPosition')
    L_(gi.outputs[0], sp.inputs['Geometry']); L_(off.outputs['Vector'], sp.inputs['Offset'])
    L_(sp.outputs['Geometry'], go.inputs[0])

    # Place BEFORE Armature so rest-space throat swell follows EVERY rig pose/location/rotation/scale!
    gn_m = body_mesh.modifiers.new('GULP_Neck_SwallowBulge', 'NODES')
    gn_m.node_group = ng
    csm = body_mesh.modifiers.new('GULP_Neck_Smooth', 'CORRECTIVE_SMOOTH')
    csm.vertex_group = 'GULP_NeckMask'; csm.factor = 0.60; csm.iterations = 3
    GC.move_before_armature(body_mesh, ['GULP_Neck_SwallowBulge', 'GULP_Neck_Smooth'])

    # Map normalized bolus progress `sim['s']` straight into character REST-SPACE throat Z!
    # Works identically whether `sim` was evaluated at origin or in rotated/translated/scaled world coords!
    sid_z, sid_a = sk_z.identifier, sk_a.identifier
    s_arr = sim.get('s')
    bz_arr, ba_arr = sim['neck_bulge_z'], sim['neck_bulge_amp']
    for i in range(0, len(ba_arr), 2):
        fr = f_start + i
        if s_arr is not None:
            z_rest = z_mouth_rest + (z_cardia_rest - z_mouth_rest) * float(s_arr[i])
        else:
            z_rest = float(bz_arr[i])
        # Convert world-metre bulge amplitude into `body_mesh` local rest space (compensated for rig scale!)
        gn_m[sid_z] = float(z_rest)
        gn_m[sid_a] = float(ba_arr[i]) * bulge_gain / rig_scale
        gn_m.keyframe_insert(data_path=f'["{sid_z}"]', frame=fr)
        gn_m.keyframe_insert(data_path=f'["{sid_a}"]', frame=fr)
    print(f'[gulp_esophagus] Coupled pinch-free rest-space neck bulge on {body_mesh.name} ({n_masked} throat verts, '
          f'z_window=[{z_lo:.3f}, {z_hi:.3f}], peak_amp={float(ba_arr.max()*bulge_gain*1000):.1f} mm)', flush=True)
    GC.require_mask(n_masked, 'couple_neck_bulge', body_mesh.name)
    return gn_m


# ---------------------------------------------------------------------------
# 8. ATTACH COMPLETE DOUBLE-WALLED HYDROSTATIC PERISTALTIC TRACT + EPIGLOTTIS
# ---------------------------------------------------------------------------
def attach(bolus=None, mouth_exit=(0.0, -0.035, 1.504), cardia_pt=(0.0, 0.008, 1.225),
           scale=1.0, sc=None, f0=1, f1=320, cache_name=None, rig=None):
    sc = sc or bpy.context.scene
    if rig is not None and rig.type == 'ARMATURE':
        # Derive anatomical mouth_exit & cardia_pt automatically from rig bones when caller passes None!
        mw_r = rig.matrix_world
        if mouth_exit is None:
            b_hd = next((rig.data.bones.get(n) for n in GC.expand_bone_names(('head', 'Head', 'neckUpper', 'neck-1', 'neck')) if n in rig.data.bones), None)
            if b_hd is not None:
                pm = mw_r @ (b_hd.head_local + Vector((0.0, -0.032, 0.042)))
                mouth_exit = (float(pm.x), float(pm.y), float(pm.z))
            else:
                mouth_exit = (0.0, -0.035, 1.504)
        if cardia_pt is None:
            b_ch = next((rig.data.bones.get(n) for n in GC.expand_bone_names(('chest-1', 'chest', 'spine2', 'spine')) if n in rig.data.bones), None)
            if b_ch is not None:
                pc = mw_r @ (b_ch.head_local + Vector((0.0, 0.008, -0.040)))
                cardia_pt = (float(pc.x), float(pc.y), float(pc.z))
            else:
                cardia_pt = (0.0, 0.008, 1.225)
    eso, info = build_doublewall_esophagus_mesh(
        mouth_exit=mouth_exit, cardia_pt=cardia_pt, scale=scale, sc=sc
    )
    mat_in, _ = build_esophagus_materials(eso)
    vest, epi = build_tracheal_vestibule_and_epiglottis(
        mouth_exit=mouth_exit, cardia_pt=cardia_pt, scale=scale, sc=sc, mat_mucosa=mat_in
    )

    is_in = info['is_inner']; tap = info['taper']; sph = info['sph']
    pin_w = np.where(is_in > 0.5, 0.28 * tap + 0.95 * (1.0 - tap), 0.58 * tap + 0.95 * (1.0 - tap))
    press_w = np.where(is_in > 0.5, (0.75 + 0.25 * sph) * tap, 0.30 * tap)
    for vgn, arr in (('ESO_pin', pin_w), ('ESO_press', press_w)):
        vg = eso.vertex_groups.new(name=vgn)
        for i, w in enumerate(arr):
            vg.add([int(i)], float(np.clip(w, 0.0, 1.0)), 'REPLACE')

    ng_name = f'GULP_EsoV3_Peristalsis_{eso.name}'
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        ng.nodes.clear(); ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(ng_name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    socks = {}
    for pn, df, mn, mx in (
        ('RestingClose', 0.28, 0.0, 0.65),
        ('PeristalsisPos', -0.30, -0.5, 1.5),
        ('PeristalsisAmp', 0.52, 0.0, 0.72),
        ('SphincterOpen', 0.0, 0.0, 1.0),
        ('BolusPad', 0.018 * scale, 0.003, 0.15),
    ):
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
    def attr(nm, dt='FLOAT'):
        n = N.new('GeometryNodeInputNamedAttribute'); n.data_type = dt; n.inputs['Name'].default_value = nm
        return n.outputs['Attribute']

    eso_s = attr('eso_s'); eso_r0 = attr('eso_r0'); eso_rad = attr('eso_rad', 'FLOAT_VECTOR')
    eso_tap = attr('eso_taper'); eso_zone = attr('eso_zone'); eso_sph = attr('eso_sph')
    eso_cos = attr('eso_cos'); eso_sin = attr('eso_sin'); eso_in = attr('eso_is_inner')

    if bolus is not None:
        oi = N.new('GeometryNodeObjectInfo'); oi.transform_space = 'RELATIVE'; oi.inputs['Object'].default_value = bolus
        prox = N.new('GeometryNodeProximity'); prox.target_element = 'FACES'
        L(oi.outputs['Geometry'], prox.inputs['Geometry'])
        dn = fm('DIVIDE', prox.outputs['Distance'], gi.outputs['BolusPad'], clamp=True)
        sm_c = fm('MULTIPLY', fm('MULTIPLY', dn, dn), fm('SUBTRACT', 3.0, fm('MULTIPLY', 2.0, dn)), clamp=True)
        comp = fm('ADD', 0.04, fm('MULTIPLY', sm_c, 0.96), clamp=True)
    else:
        comp = fm('ADD', 1.0, 0.0)

    sa_c = N.new('GeometryNodeStoreNamedAttribute'); sa_c.data_type = 'FLOAT'; sa_c.domain = 'POINT'; sa_c.inputs['Name'].default_value = 'eso_comp'
    L(gi.outputs[0], sa_c.inputs['Geometry']); L(comp, sa_c.inputs['Value'])

    ds_p = fm('DIVIDE', fm('SUBTRACT', eso_s, gi.outputs['PeristalsisPos']), 0.052)
    p_ring = fm('MULTIPLY', fm('MULTIPLY', gi.outputs['PeristalsisAmp'], eso_zone),
                fm('EXPONENT', fm('MULTIPLY', -0.5, fm('MULTIPLY', ds_p, ds_p))))
    ds_r = fm('DIVIDE', fm('SUBTRACT', eso_s, fm('ADD', gi.outputs['PeristalsisPos'], 0.062)), 0.062)
    r_lead = fm('MULTIPLY', fm('MULTIPLY', gi.outputs['PeristalsisAmp'], fm('MULTIPLY', eso_zone, 0.38)),
                fm('EXPONENT', fm('MULTIPLY', -0.5, fm('MULTIPLY', ds_r, ds_r))))

    ang = fm('ARCTAN2', eso_sin, eso_cos)
    sph_closed = fm('SUBTRACT', 1.0, gi.outputs['SphincterOpen'], clamp=True)
    rosette = fm('ADD', 0.72, fm('MULTIPLY', fm('COSINE', fm('MULTIPLY', ang, 6.0)), 0.14))
    sph_in = fm('MULTIPLY', fm('MULTIPLY', eso_sph, sph_closed), fm('MULTIPLY', rosette, fm('ADD', 0.45, fm('MULTIPLY', eso_in, 0.55))))

    rest_in = fm('MULTIPLY', fm('MULTIPLY', gi.outputs['RestingClose'], eso_zone), comp)
    tot_in = fm('MAXIMUM', fm('MINIMUM', fm('ADD', fm('SUBTRACT', fm('ADD', rest_in, p_ring), r_lead), sph_in), 0.78), -0.30)
    dr = fm('MULTIPLY', fm('MULTIPLY', fm('MULTIPLY', tot_in, eso_r0), eso_tap), -1.0)
    v_off = N.new('ShaderNodeVectorMath'); v_off.operation = 'SCALE'
    L(eso_rad, v_off.inputs[0]); L(dr, v_off.inputs['Scale'])
    sp = N.new('GeometryNodeSetPosition')
    L(sa_c.outputs['Geometry'], sp.inputs['Geometry']); L(v_off.outputs['Vector'], sp.inputs['Offset'])
    L(sp.outputs['Geometry'], go.inputs[0])
    gn_macro = eso.modifiers.new('ESO_Peristalsis', 'NODES'); gn_macro.node_group = ng

    bcoll = bpy.data.collections.new(eso.name + '_BolusColl')
    sc.collection.children.link(bcoll)
    if bolus is not None:
        if not any(m.type == 'COLLISION' for m in bolus.modifiers):
            bolus.modifiers.new('Collision', 'COLLISION')
        bolus.collision.thickness_outer = 0.0018 * scale; bolus.collision.damping = 0.55; bolus.collision.cloth_friction = 2.0
        if bolus.name not in bcoll.objects:
            bcoll.objects.link(bolus)

    cm = eso.modifiers.new('ESO_HydroWall_Cloth', 'CLOTH')
    cs, cc = cm.settings, cm.collision_settings
    cs.quality = 5; cs.mass = 0.22; cs.air_damping = 3.0
    cs.tension_stiffness = 50.0; cs.compression_stiffness = 26.0; cs.shear_stiffness = 26.0; cs.bending_stiffness = 2.4
    cs.tension_damping = 10.0; cs.compression_damping = 10.0; cs.shear_damping = 8.0
    cs.vertex_group_mass = 'ESO_pin'; cs.pin_stiffness = 3.2
    cs.rest_shape_key = eso.data.shape_keys.key_blocks['Basis']
    cs.effector_weights.gravity = 0.02
    cs.use_internal_springs = True; cs.internal_spring_max_length = 0.011 * scale; cs.internal_spring_max_diversion = 0.785
    cs.internal_tension_stiffness = 46.0; cs.internal_compression_stiffness = 46.0
    cs.use_pressure = True; cs.uniform_pressure_force = 0.30; cs.pressure_factor = 1.0; cs.vertex_group_pressure = 'ESO_press'
    cc.use_collision = (bolus is not None); cc.collection = bcoll if bolus is not None else None
    cc.distance_min = 0.0018 * scale; cc.collision_quality = 2; cc.impulse_clamp = 0.015 * scale
    cc.use_self_collision = True; cc.self_distance_min = 0.0012 * scale; cc.self_friction = 2.0
    cm.point_cache.frame_start = f0; cm.point_cache.frame_end = f1
    cm.point_cache.use_disk_cache = True; cm.point_cache.name = cache_name or f'GULP_esophagus_cloth_{eso.name}'

    csm = eso.modifiers.new('ESO_Smooth_Pre', 'CORRECTIVE_SMOOTH'); csm.factor = 0.35; csm.iterations = 2
    sub = eso.modifiers.new('ESO_Subsurf', 'SUBSURF'); sub.levels = 1; sub.render_levels = 2

    ng2_name = f'GULP_EsoV3_ConcentricRings_{eso.name}'
    ng2 = bpy.data.node_groups.get(ng2_name)
    if ng2 is not None:
        ng2.nodes.clear(); ng2.interface.clear()
    else:
        ng2 = bpy.data.node_groups.new(ng2_name, 'GeometryNodeTree')
    ng2.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng2.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    sk_rd = ng2.interface.new_socket('RingDepth', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_rd.default_value = 0.0015 * scale; sk_rd.min_value = 0.0; sk_rd.max_value = 0.012
    sk_sd = ng2.interface.new_socket('SphincterLobeDepth', in_out='INPUT', socket_type='NodeSocketFloat')
    sk_sd.default_value = 0.0028 * scale; sk_sd.min_value = 0.0; sk_sd.max_value = 0.015
    N2, L2 = ng2.nodes, ng2.links.new
    gi2, go2 = N2.new('NodeGroupInput'), N2.new('NodeGroupOutput')
    def fm2(op, a, b=None):
        n = N2.new('ShaderNodeMath'); n.operation = op
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): n.inputs[i].default_value = float(x)
            else: L2(x, n.inputs[i])
        return n.outputs[0]
    def at2(nm):
        n = N2.new('GeometryNodeInputNamedAttribute'); n.data_type = 'FLOAT'; n.inputs['Name'].default_value = nm
        return n.outputs['Attribute']

    nrm2 = N2.new('GeometryNodeInputNormal').outputs['Normal']
    s2 = at2('eso_s'); cos2 = at2('eso_cos'); sin2 = at2('eso_sin'); comp2 = at2('eso_comp')
    tap2 = at2('eso_taper'); inn2 = at2('eso_is_inner'); zone2 = at2('eso_zone'); sph2 = at2('eso_sph')
    ang2 = fm2('ARCTAN2', sin2, cos2)

    ring_phase = fm2('ADD', fm2('MULTIPLY', s2, 32.0 * 2.0 * math.pi),
                     fm2('MULTIPLY', fm2('SINE', fm2('MULTIPLY', ang2, 3.0)), 0.45))
    r_prim = fm2('SINE', ring_phase)
    r_fine = fm2('MULTIPLY', fm2('SINE', fm2('MULTIPLY', s2, 64.0 * 2.0 * math.pi)), 0.30)
    rings_raw = fm2('MULTIPLY', fm2('ADD', r_prim, r_fine), zone2)
    sph_lobes = fm2('MULTIPLY', fm2('COSINE', fm2('MULTIPLY', ang2, 6.0)), sph2)

    comb_hi = fm2('ADD', rings_raw, fm2('MULTIPLY', sph_lobes, 1.15))
    sa_f = N2.new('GeometryNodeStoreNamedAttribute'); sa_f.data_type = 'FLOAT'; sa_f.domain = 'POINT'; sa_f.inputs['Name'].default_value = 'eso_ring_hi'
    L2(gi2.outputs[0], sa_f.inputs['Geometry']); L2(comb_hi, sa_f.inputs['Value'])

    r01 = fm2('MAXIMUM', fm2('MULTIPLY', fm2('ADD', rings_raw, 1.15), 0.45), 0.0)
    s01 = fm2('MAXIMUM', fm2('MULTIPLY', fm2('ADD', sph_lobes, 1.0), 0.5), 0.0)
    d_ring = fm2('MULTIPLY', r01, fm2('MULTIPLY', gi2.outputs['RingDepth'], fm2('ADD', 0.35, fm2('MULTIPLY', comp2, 0.65))))
    d_sph = fm2('MULTIPLY', s01, fm2('MULTIPLY', gi2.outputs['SphincterLobeDepth'], comp2))
    sc_v = fm2('MULTIPLY', fm2('ADD', d_ring, d_sph), fm2('MULTIPLY', inn2, tap2))

    off2 = N2.new('ShaderNodeVectorMath'); off2.operation = 'SCALE'; L2(nrm2, off2.inputs[0]); L2(sc_v, off2.inputs['Scale'])
    sp2 = N2.new('GeometryNodeSetPosition'); L2(sa_f.outputs['Geometry'], sp2.inputs['Geometry']); L2(off2.outputs['Vector'], sp2.inputs['Offset'])
    L2(sp2.outputs['Geometry'], go2.inputs[0])
    gn_rings = eso.modifiers.new('ESO_ConcentricRings', 'NODES'); gn_rings.node_group = ng2

    if bolus is not None:
        CP.add(eso, [bolus], pad=0.0022 * scale, maxd=0.045 * scale, name='BR_eso_bolus', factor=1.0)

    return dict(esophagus=eso, epiglottis=epi, tracheal_vestibule=vest, bolus=bolus,
                gn=gn_macro, gn_rings=gn_rings, socks=socks, cloth=cm, info=info)


def key_peristalsis(handle, frame, wave_pos=-0.30, wave_amp=0.52, resting_close=0.28,
                    sphincter_open=0.0, epiglottis_fold=0.0):
    gn, socks = handle['gn'], handle['socks']
    for pn, val in (
        ('PeristalsisPos', wave_pos),
        ('PeristalsisAmp', wave_amp),
        ('RestingClose', resting_close),
        ('SphincterOpen', sphincter_open),
    ):
        sid = socks[pn]
        gn[sid] = float(val)
        gn.keyframe_insert(data_path=f'["{sid}"]', frame=frame)
    if handle.get('epiglottis') is not None:
        key_epiglottis(handle['epiglottis'], frame, fold_01=epiglottis_fold)


bake = GC.bake_cloth   # free + re-bake handle['cloth']
