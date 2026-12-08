# gulp_swallow_skin.py -- Claude. Part 3 of the classic swallow, the skin answering the bolus: lips, cheeks and throat pushed out
# where the bolus (the soft cage of gulp_swallow_bolus) comes within a margin of them from inside, or would pass through them; the push
# scaled by a stiffness map (lips softest, cheeks soft, throat firmer) and blurred over the
# skin so it reads as a round lump, not a dent of the cage. A Geometry Nodes modifier on the body after the armature (before subdivision):
# it reads the cage's evaluated surface every frame, so the lump goes down the throat with the bolus. No simulation of its own (it can't
# explode); the cage does not collide with the body, so there is no dependency loop.
#   import gulp_swallow_skin as SK; SK.add(body, cage, tract_info, rig, margin=0.006, gain=..., blur=12)
import bpy
import numpy as np
def region_weights(body, T, rig, near=0.075, lips_k=1.0, cheek_k=0.9, throat_k=0.7, jaw_k=0.25, m_lips=0.010, m_jaw=0.004, m_throat=0.022,
                   name='SW_bulge'):
    """Per-vertex gain (vertex group SW_bulge) and margin (SW_margin, metres / 0.05) by the nearest stretch of the tract: rings 0-1 lips,
    2-3 cheeks, 4-5 the bend under the jaw (barely pushed: it creases where the jaw meets the neck), 6+ throat (a deep margin:
    the lump is wanted there). Computed in the character's rest pose."""
    C = np.array(T['centre']); n = len(C)
    K = np.array([lips_k, lips_k, cheek_k, cheek_k, jaw_k, jaw_k] + [throat_k] * (n - 6)); Mg = np.array([m_lips] * 4 + [m_jaw] * 2 + [m_throat] * (n - 6))
    Mw = body.matrix_world; V = np.array([list(Mw @ v.co) for v in body.data.vertices])
    best = np.full(len(V), 9.0); kk = np.zeros(len(V)); mm = np.zeros(len(V))
    for i in range(n - 1):
        a, b = C[i], C[i + 1]; ab = b - a; t = np.clip(((V - a) @ ab) / (ab @ ab), 0, 1); p = a + np.outer(t, ab); d = np.linalg.norm(V - p, axis=1)
        m = d < best; best[m] = d[m]; kk[m] = (K[i] * (1 - t) + K[i + 1] * t)[m]; mm[m] = (Mg[i] * (1 - t) + Mg[i + 1] * t)[m]
    w = np.clip(1 - best / near, 0, 1); w = w * w * (3 - 2 * w) * kk
    ztop = C[0][2] + 0.012; zz = V[:, 2]; w *= np.clip((ztop - zz) / 0.012 + 1.0, 0, 1)      # nothing above the upper lip (not the nose)
    vg = body.vertex_groups.get(name) or body.vertex_groups.new(name=name); vm = body.vertex_groups.get('SW_margin') or body.vertex_groups.new(name='SW_margin')
    idx = np.nonzero(w > 1e-3)[0]
    for i in idx: vg.add([int(i)], float(w[i]), 'REPLACE'); vm.add([int(i)], float(np.clip(mm[i] / 0.05, 0, 1)), 'REPLACE')
    return len(idx)


def nose_cap(body, T, at=0.009, ramp=0.006, reach=0.07, name='SW_nocap'):
    """Keeps the nose still at the swallow: the push runs along the skin's normals and the blur
    spreads it past the SW_bulge map, so the underside of the nose (normals pointing down) would be pushed down with the upper lip. SW_nocap
    is 0 up to 'at' above the tract's first ring (the lips) and 1 from at + ramp, within 'reach' of it; the push is scaled by 1 - SW_nocap
    after the blur. Rest pose, as region_weights."""
    C0 = np.array(T['centre'][0]); Mw = body.matrix_world; V = np.array([list(Mw @ v.co) for v in body.data.vertices])
    c = np.clip((V[:, 2] - (C0[2] + at)) / ramp, 0, 1); c[np.linalg.norm(V - C0, axis=1) > reach] = 0.0
    vg = body.vertex_groups.get(name) or body.vertex_groups.new(name=name); idx = np.nonzero(c > 1e-3)[0]
    for i in idx: vg.add([int(i)], float(c[i]), 'REPLACE')
    return len(idx)


def _tree(name, margin, gain, blur, dmax=0.03, lip_gate=None, seg=0, cap=False):
    nt = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    nt.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    nt.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = nt.nodes; Lk = nt.links.new
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    oi = N.new('GeometryNodeObjectInfo'); oi.transform_space = 'RELATIVE'; oi.name = 'cage'
    gp = N.new('GeometryNodeProximity'); gp.target_element = 'FACES'; Lk(oi.outputs['Geometry'], gp.inputs[0])
    pos = N.new('GeometryNodeInputPosition'); nrm = N.new('GeometryNodeInputNormal')
    sub = N.new('ShaderNodeVectorMath'); sub.operation = 'SUBTRACT'; Lk(gp.outputs['Position'], sub.inputs[0]); Lk(pos.outputs[0], sub.inputs[1])
    dot = N.new('ShaderNodeVectorMath'); dot.operation = 'DOT_PRODUCT'; Lk(sub.outputs[0], dot.inputs[0]); Lk(nrm.outputs[0], dot.inputs[1])
    nm = N.new('GeometryNodeInputNamedAttribute'); nm.data_type = 'FLOAT'; nm.inputs['Name'].default_value = 'SW_margin'
    mgs = N.new('ShaderNodeMath'); mgs.operation = 'MULTIPLY'; Lk(nm.outputs['Attribute'], mgs.inputs[0]); mgs.inputs[1].default_value = 0.05 * margin / 0.012
    add = N.new('ShaderNodeMath'); add.operation = 'ADD'; Lk(dot.outputs['Value'], add.inputs[0]); Lk(mgs.outputs[0], add.inputs[1])   # margin by region
    mx = N.new('ShaderNodeMath'); mx.operation = 'MAXIMUM'; Lk(add.outputs[0], mx.inputs[0]); mx.inputs[1].default_value = 0.0
    na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'SW_bulge'
    mr = N.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'; Lk(gp.outputs['Distance'], mr.inputs['Value'])   # only near the bolus
    mr.inputs['From Min'].default_value = dmax * 0.5; mr.inputs['From Max'].default_value = dmax; mr.inputs['To Min'].default_value = 1.0; mr.inputs['To Max'].default_value = 0.0
    w2 = N.new('ShaderNodeMath'); w2.operation = 'MULTIPLY'; Lk(na.outputs['Attribute'], w2.inputs[0]); Lk(mr.outputs['Result'], w2.inputs[1])
    mul = N.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'; Lk(mx.outputs[0], mul.inputs[0]); Lk(w2.outputs[0], mul.inputs[1])
    if lip_gate is not None and seg:   # the push draws skin toward a bolus in front of it as well as pushing it out from one behind it (what
        #  makes the swell under the jaw), so a bolus held before the face would pull the upper lip out toward it. A bolus point counts only once
        #  it is inside the mouth: the nearest bolus point's distance in front of the tract's first ring, along the mouth's axis (rings 0 -> 1, read
        #  from the tract every frame, so it follows the head), fades the push out between lip_gate[0] -/+ lip_gate[1].
        s0, ramp = lip_gate; ti = N.new('GeometryNodeObjectInfo'); ti.transform_space = 'RELATIVE'; ti.name = 'tract'
        ix = N.new('GeometryNodeInputIndex'); tp = N.new('GeometryNodeInputPosition'); C = []
        for k in (0, 1):
            lo = N.new('ShaderNodeMath'); lo.operation = 'GREATER_THAN'; Lk(ix.outputs[0], lo.inputs[0]); lo.inputs[1].default_value = k * seg - 0.5
            hi = N.new('ShaderNodeMath'); hi.operation = 'LESS_THAN'; Lk(ix.outputs[0], hi.inputs[0]); hi.inputs[1].default_value = (k + 1) * seg - 0.5
            both = N.new('ShaderNodeMath'); both.operation = 'MULTIPLY'; Lk(lo.outputs[0], both.inputs[0]); Lk(hi.outputs[0], both.inputs[1])
            cmpb = N.new('FunctionNodeCompare'); cmpb.data_type = 'FLOAT'; cmpb.operation = 'GREATER_THAN'; Lk(both.outputs[0], cmpb.inputs[0]); cmpb.inputs[1].default_value = 0.5
            st = N.new('GeometryNodeAttributeStatistic'); st.data_type = 'FLOAT_VECTOR'; st.domain = 'POINT'
            Lk(ti.outputs['Geometry'], st.inputs['Geometry']); Lk(cmpb.outputs[0], st.inputs['Selection']); Lk(tp.outputs[0], st.inputs['Attribute']); C.append(st)
        ax = N.new('ShaderNodeVectorMath'); ax.operation = 'SUBTRACT'; Lk(C[0].outputs['Mean'], ax.inputs[0]); Lk(C[1].outputs['Mean'], ax.inputs[1])
        axn = N.new('ShaderNodeVectorMath'); axn.operation = 'NORMALIZE'; Lk(ax.outputs[0], axn.inputs[0])
        rl = N.new('ShaderNodeVectorMath'); rl.operation = 'SUBTRACT'; Lk(gp.outputs['Position'], rl.inputs[0]); Lk(C[0].outputs['Mean'], rl.inputs[1])
        fw = N.new('ShaderNodeVectorMath'); fw.operation = 'DOT_PRODUCT'; Lk(rl.outputs[0], fw.inputs[0]); Lk(axn.outputs[0], fw.inputs[1])
        lg = N.new('ShaderNodeMapRange'); lg.interpolation_type = 'SMOOTHSTEP'; Lk(fw.outputs['Value'], lg.inputs['Value']); lg.name = 'lip_gate'
        lg.inputs['From Min'].default_value = s0 - ramp; lg.inputs['From Max'].default_value = s0 + ramp; lg.inputs['To Min'].default_value = 1.0; lg.inputs['To Max'].default_value = 0.0
        mul2 = N.new('ShaderNodeMath'); mul2.operation = 'MULTIPLY'; Lk(mul.outputs[0], mul2.inputs[0]); Lk(lg.outputs['Result'], mul2.inputs[1]); mul = mul2
    mg = N.new('ShaderNodeMath'); mg.operation = 'MULTIPLY'; Lk(mul.outputs[0], mg.inputs[0]); mg.inputs[1].default_value = gain; mg.name = 'gain'
    bl = N.new('GeometryNodeBlurAttribute'); bl.data_type = 'FLOAT'; Lk(mg.outputs[0], bl.inputs[0]); bl.inputs['Iterations'].default_value = blur; bl.name = 'blur'
    # blurring lowers the peak: scale back so the cage stays covered (peak preserved roughly)
    cp = N.new('ShaderNodeMath'); cp.operation = 'MAXIMUM'; Lk(bl.outputs[0], cp.inputs[0]); Lk(mg.outputs[0], cp.inputs[1])
    if cap:   # not the nose (nose_cap), after the blur
        nc = N.new('GeometryNodeInputNamedAttribute'); nc.data_type = 'FLOAT'; nc.inputs['Name'].default_value = 'SW_nocap'
        inv = N.new('ShaderNodeMath'); inv.operation = 'SUBTRACT'; inv.inputs[0].default_value = 1.0; Lk(nc.outputs['Attribute'], inv.inputs[1])
        cpc = N.new('ShaderNodeMath'); cpc.operation = 'MULTIPLY'; Lk(cp.outputs[0], cpc.inputs[0]); Lk(inv.outputs[0], cpc.inputs[1]); cp = cpc
    off = N.new('ShaderNodeVectorMath'); off.operation = 'SCALE'; Lk(nrm.outputs[0], off.inputs[0]); Lk(cp.outputs[0], off.inputs['Scale'])
    sp = N.new('GeometryNodeSetPosition'); Lk(gi.outputs[0], sp.inputs['Geometry']); Lk(off.outputs[0], sp.inputs['Offset'])
    Lk(sp.outputs[0], go.inputs[0])
    return nt
def add(body, cage, T, rig, margin=0.012, gain=1.0, blur=10, near=0.075, lips_k=1.0, cheek_k=0.9, throat_k=0.7, dmax=0.03, jaw_k=0.25, m_throat=0.022, lip_gate=(0.012, 0.006), say=print, nose=None):
    """margin scales the region margins (0.012 = as listed in region_weights). nose=(at, ramp): nose_cap."""
    n = region_weights(body, T, rig, near, lips_k, cheek_k, throat_k, jaw_k=jaw_k, m_throat=m_throat)
    if nose is not None: say('[skin] nose cap', nose, nose_cap(body, T, at=nose[0], ramp=nose[1]), 'verts')
    seg = len(T['tract'].data.vertices) // len(T['centre']) if lip_gate is not None else 0
    nt = _tree('SWALLOW_skin_' + body.name, margin, gain, blur, dmax, lip_gate, seg, cap=nose is not None); nt.nodes['cage'].inputs['Object'].default_value = cage
    if seg: nt.nodes['tract'].inputs['Object'].default_value = T['tract']
    md = body.modifiers.new('SWALLOW_skin', 'NODES'); md.node_group = nt
    sw = [i for i, m in enumerate(body.modifiers) if m.type == 'SUBSURF']
    am = [i for i, m in enumerate(body.modifiers) if m.type == 'ARMATURE']
    idx = sw[0] if sw else len(body.modifiers) - 1
    if am and idx <= am[-1]: idx = am[-1] + 1
    with bpy.context.temp_override(object=body, active_object=body):
        bpy.ops.object.modifier_move_to_index(modifier=md.name, index=min(idx, len(body.modifiers) - 1))
    say('[skin]', body.name, n, 'verts in the map; at', [m.name for m in body.modifiers].index(md.name), 'of', [m.name for m in body.modifiers])
    return md
