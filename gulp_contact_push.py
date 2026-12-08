# gulp_contact_push.py -- Claude. Keeps hair and garments out of skin: a render-time push-out, the usual last step after hair sims and
# cloth: every frame each point of the object (hair strand
# points, or a garment's vertices) finds the nearest point on the colliders' evaluated (deformed) skin; a point inside it, or nearer than
# pad, is moved out along the skin normal to pad. Strand roots are left on the scalp (a ramp on the strand parameter, r0 -> r1); points more
# than maxd inside are left alone (the nearest surface there may be the far side of a limb). A geometry-nodes modifier, last on the stack.
# Nothing is baked or saved.
#   as a module: import gulp_contact_push as CP; CP.add(obj, [colliders], pad=0.004, r0=0.08, r1=0.22, maxd=0.06)
#   as a script:  ... --python gulp_contact_push.py -- push="<obj>:<coll>+<coll>:<pad>[:r0:r1:maxd];<obj>:..."
import bpy, sys
def say(*a): print('[contact]', *a, flush=True)
def add(obj, colliders, pad=0.004, r0=0.08, r1=0.22, maxd=0.06, name='CL_ContactPush', group=None, index=None, inward=False, reach=0.012, factor=1.0):
    # factor: the share of the push applied (0.5 each for two bodies pushed out of each other)
    # inward=True: the reverse, for a body under a garment: points of obj within reach of the collider (the garment) are kept pad BEHIND
    # its surface (along its normal), so skin never pokes out between a coarse garment's vertices
    cols = [c for c in colliders if c is not None and c is not obj]
    if obj is None or not cols: say('skipped', obj.name if obj else None, [c.name for c in cols]); return None
    ng = bpy.data.node_groups.new(name + ' ' + obj.name, 'GeometryNodeTree'); N = ng.nodes; L = ng.links
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = N.new('NodeGroupInput'); go = N.new('NodeGroupOutput')
    # the colliders, in this object's space
    js = N.new('GeometryNodeJoinGeometry')
    for c in cols:
        oi = N.new('GeometryNodeObjectInfo'); oi.transform_space = 'RELATIVE'; oi.inputs['Object'].default_value = c
        L.new(oi.outputs['Geometry'], js.inputs[0])
    pos = N.new('GeometryNodeInputPosition'); nrm = N.new('GeometryNodeInputNormal')
    sq = N.new('GeometryNodeSampleNearestSurface'); sq.data_type = 'FLOAT_VECTOR'
    L.new(js.outputs[0], sq.inputs['Mesh']); L.new(pos.outputs[0], sq.inputs['Value']); L.new(pos.outputs[0], sq.inputs['Sample Position'])
    sn = N.new('GeometryNodeSampleNearestSurface'); sn.data_type = 'FLOAT_VECTOR'
    L.new(js.outputs[0], sn.inputs['Mesh']); L.new(nrm.outputs[0], sn.inputs['Value']); L.new(pos.outputs[0], sn.inputs['Sample Position'])
    def vm(op, a, b=None):
        n_ = N.new('ShaderNodeVectorMath'); n_.operation = op; L.new(a, n_.inputs[0])
        if b is not None: L.new(b, n_.inputs[1])
        return n_
    def fm(op, a, b, clamp=False):
        n_ = N.new('ShaderNodeMath'); n_.operation = op; n_.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if isinstance(x, (int, float)): n_.inputs[i].default_value = x
            else: L.new(x, n_.inputs[i])
        return n_.outputs[0]
    nn = vm('NORMALIZE', sn.outputs['Value'])
    rel = vm('SUBTRACT', pos.outputs[0], sq.outputs['Value'])
    d = vm('DOT_PRODUCT', rel.outputs[0], nn.outputs[0]).outputs['Value']
    if inward:
        push = fm('MINIMUM', fm('SUBTRACT', -pad, d), 0.0)                   # (-pad - d) where negative: in behind the garment
        near = fm('LESS_THAN', vm('LENGTH', rel.outputs[0]).outputs['Value'], reach)
        w = fm('MULTIPLY', push, near)
    else:
        push = fm('MAXIMUM', fm('SUBTRACT', pad, d), 0.0)                   # pad - d where positive
        deep = fm('GREATER_THAN', d, -maxd)                                  # not too deep inside
        w = fm('MULTIPLY', push, deep)
    if obj.type == 'CURVES':                                                 # roots stay on the scalp
        sp = N.new('GeometryNodeSplineParameter')
        mr = N.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'; mr.clamp = True
        mr.inputs['From Min'].default_value = r0; mr.inputs['From Max'].default_value = r1
        L.new(sp.outputs['Factor'], mr.inputs['Value']); w = fm('MULTIPLY', w, mr.outputs['Result'])
    if group:                                                                # a mesh: only this vertex group (its weights)
        na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = group
        w = fm('MULTIPLY', w, na.outputs['Attribute'])
    if factor != 1.0: w = fm('MULTIPLY', w, float(factor))
    off = N.new('ShaderNodeVectorMath'); off.operation = 'SCALE'; L.new(nn.outputs[0], off.inputs[0]); L.new(w, off.inputs['Scale'])
    setp = N.new('GeometryNodeSetPosition'); L.new(gi.outputs[0], setp.inputs['Geometry']); L.new(off.outputs[0], setp.inputs['Offset'])
    L.new(setp.outputs[0], go.inputs[0])
    md = obj.modifiers.new(name, 'NODES'); md.node_group = ng
    if index is not None:
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.modifier_move_to_index(modifier=md.name, index=index)
    say(obj.name, ('group %s' % group) if group else '', 'pushed out of', [c.name for c in cols], 'pad %.1f mm' % (pad * 1000), 'roots %.2f-%.2f' % (r0, r1) if obj.type == 'CURVES' else '', 'stack', [m.name for m in obj.modifiers])
    return md
if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in (sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []) if '=' in a)
    OB = bpy.data.objects
    for it in [x for x in kv.get('push', '').split(';') if x]:
        p = it.split(':')
        def get_(n): return OB.get(n) or OB.get(n.replace('_', ' '))      # (names with spaces can be given with underscores)
        o = get_(p[0]); cs = [get_(c) for c in p[1].split('+')]
        miss = [c for c, oc in zip(p[1].split('+'), cs) if oc is None]
        if miss: say('missing colliders', miss)
        f = [float(x) for x in p[2:]] + [None] * 4
        add(o, cs, pad=f[0] or 0.004, r0=f[1] if f[1] is not None else 0.08, r1=f[2] if f[2] is not None else 0.22, maxd=f[3] if f[3] is not None else 0.06)
