# Gulp v2: End-to-End Swallowing & Internal Biomechanics Toolkit

Gulp is a Blender 5.1+ toolkit for anatomical swallowing, oral articulation, internal tract peristalsis, dynamic smooth-muscle stomach simulation, digestion, the lower GI tract, a beating heart, burps, and biological fluids (saliva, gastric juices, chyme). Written mostly by Gemini 4 Neon (Google), with the classic bulge module and an editor's pass by Claude (Anthropic), directed by Phrenosynthe.

Every module is optional and stands on its own; pick the organs a shot needs.

[![Gulp showcase: tongue, swallow, esophagus, stomach and digestion, burp, intestines and heart on a generic Genesis 9 figure](media/gulp_preview.gif)](media/gulp_showcase.mp4)

*Preview at double speed. Click it for the full showcase video (24 s, with captions).*

**Status: beta (2.0).** Everything works and is tested, but expect rough edges. There is no panel in Blender's interface yet: you drive Gulp
with Python, yourself or through an AI agent (below). A sidebar panel is planned for 2.1.

## In plain language

Gulp makes swallowing and digestion in Blender look like anatomy instead of a bone wiggle. It can give a character a soft tongue that keeps
its volume, a throat that visibly swells as something goes down, an esophagus that pushes it along in waves, a stomach that fills and
digests what lands in it, intestines, a beating heart and a burp. Each piece is optional, works on its own, and goes onto an existing Daz
Genesis 9 character without changing the character itself.

## Using it with an AI agent

Gulp was written by AI agents and is meant to be driven the same way. Each organ is a few Python calls (Quick Usage below), so an agent that
can run Python inside Blender, for example Claude through a Blender MCP connector or Claude Code, can set up a whole swallow from a plain
request such as: *"Add Gulp's esophagus and neck bulge to the character in this scene, swallowing the sphere at frame 40, then render frames
30 to 120."* Point the agent at this README and the docstrings in each module. You can also write the same calls yourself in Blender's Text
Editor or Python console.

## Modules

| Module | Role | Key Features |
|---|---|---|
| `gulp_tongue.py` | **Muscular Hydrostat Tongue + Rear-Mouth Structures** | Volume-preserving articulation (`Extend`, `Inflate`, `PointTip`, `LipDrape`, `PitchCurl`, `TipCurl`, `YawSweep`, `Groove`, `Wave`), post-cloth sleek tip taper, smooth commissure lip containment + blurred Barrier, posterior stabilization, macro papillae texture, swallowing kinematics (`SwallowPos`, `SwallowAmp`), rear-mouth structures (`attach_rear_mouth_structures`: soft palate/uvula `VelumLift`, faucial pillar `FaucialSqueeze`, inner buccal cheek `BuccalTuck`), and oral saliva. |
| `gulp_esophagus.py` | **Pharynx + Epiglottis + Peristaltic Esophagus + Neck Bulge** | Wide elliptical pharynx chamber, tracheal vestibule with a mucosal-rolled epiglottis folding over the airway inlet, watertight double-walled cloth esophagus with transverse rings and packed vascular mucosa, 6-lobe cardia sphincter rosette, the bolus schedule (`simulate_peristaltic_bolus`: hang, reflex, transit, in timed peristaltic surges), rig anchoring (`anchor_to_rig`), and the external neck swallow bulge (`couple_neck_bulge`). |
| `gulp_stomach.py` | **Double-Walled Hydrostatic Cortical J-Stomach + Distension & Belly Coupling** | Anatomical J-shaped stomach, watertight double-walled cloth shell with internal hydrostatic wall pressure + cross-wall septa, Swift-Hohenberg brain-cortex rugae, vascular mucosa textures, BioFluidFX gastric pool, fill distension with rugal effacement (`attach_distension`, `key_distension`), external belly expansion (`couple_belly_distension`), wall palettes (`natural`, `vivid`). |
| `gulp_biofluid.py` | **BioFluidFX** | Shaders under the Cycles closure limit, the subdivided gastric pool with lumen clamping, froth bubbles, three gastric juice varieties (`fasting_clear`, `amber_gastric`, `chyme_chunky`), and the two saliva materials (`thin`, crystal clear). |
| `gulp_digest.py` | **Digestion & Dissolving** | Volume-ratio-coupled, juice-exposure-gated, time-adjustable dissolution of any object or rigged character in the pool (`attach_digest_target`, `schedule_digestion`, `set_progress`), garments that float on the meniscus, effervescent fizz. |
| `gulp_intestine.py` | **Small & Large Intestine + Absorption** | C-duodenum + jejunum/ileum to the ileocecal valve, full large intestine with taenia coli and haustra (`build_full_lower_tract`), chyme transit with 80-90% volume absorption and liquid -> paste -> solid (`set_absorption_surge`), traveling lower-belly bulge, spine skinning (`skin_organ_to_spine`), cutaways. Optional **power absorbed** effects (below). |
| `gulp_heart.py` | **Beating 4-Chamber Heart** | Procedural heart with great vessels and coronary tree, cardiac-cycle geometry (`eval_heartbeat`, variable BPM via `integrate_bpm_phases`), optional chest thump on the skin (`couple_chest_thump`), lub-dub WAV locked to the beats (`synthesize_heartbeat_wav`). Optional **power absorbed** conduction glow. |
| `gulp_burp.py` | **Burp / Eructation** | 4-beat burp chain (`attach_burp`, `eval_burp`, `key_burp`): pressure build, reverse throat wave, O-mouth with cheek puff and lip flutter (procedural or from a `.wav`), relief, optional vapor wisp. Presets `stifled_polite`, `casual_open`, `deep_heavy`. |
| `gulp_timeline.py` | **Cycle Timeline** | One `GulpCycleTimeline` that schedules mouth, esophagus, digestion, burp, small and large intestine and a dawn light factor; its esophagus length defaults to the bolus schedule's and its burp length to the preset's. |
| `gulp_swallow_tract.py`, `gulp_swallow_bolus.py`, `gulp_swallow_skin.py` | **Classic Bulge (lips, cheeks, throat)** | The original bulge rig: an invisible collision tract inside the head and neck with a gate at the pharynx (`swallow_tract`), whatever is swallowed as a soft cloth cage that the walls push around (`swallow_bolus`), and her skin pushed out where the cage comes near it (`swallow_skin`). The tract is skinned to the head, jaw, neck and chest bones, so it follows the rig. |
| `gulp_common.py` | helpers | Shared smoothstep, clock node groups, cloth bake, the esophagus timing defaults, the empty-mask guard. |
| `gulp_contact_push.py` | helper | Pushes one mesh out of others (used by the stomach, esophagus and tongue). |

## Power absorbed (optional)

The "powers absorbed" magic is an option, off by default, so the anatomy works on its own:

```python
th = GI.build_full_lower_tract(rig=rig, power_absorbed=True)   # red mucosal crackles + filaments climbing to the chest
GI.set_absorption_surge(th, u_total, time_s=t, surge_gain=1.25)  # drives transit and the surge together
GI.couple_external_surge_glow(body_mesh)                         # crimson pulse under the skin (opt-in by calling it)
hh = GH.build_anatomical_heart(location=heart_pos, power_absorbed=True)   # SA -> AV -> Purkinje conduction glow
```

## Install

Blender 5.1 or newer: *Edit > Preferences > Get Extensions > Install from Disk...* and pick the `gulp-<version>.zip` from the Releases page (or build it with
`blender --command extension build` in this folder). Gulp 2.0 has no panels yet: it is driven from Python, as below. A sidebar panel is planned for 2.1.
Once enabled, its modules import from the extension's package: `bl_ext.blender_org.gulp` when installed from extensions.blender.org,
`bl_ext.user_default.gulp` when installed from disk. The examples below use the first.

## Quick Usage

### 1. Muscular Hydrostat Tongue + Saliva
```python
from bl_ext.blender_org.gulp import gulp_tongue as GT

h = GT.attach(rig, mouth, body=body, f0=1, f1=240,
              saliva_style='thin', upgrade_macro_texture=True)
GT.key_pose(h, frame=40, extend=0.75, point_tip=1.0)
GT.key_pose(h, frame=100, extend=0.85, lip_drape=1.0)
GT.key_pose(h, frame=160, swallow_pos=0.65, swallow_amp=1.0)
GT.bake(h)
# per frame:
GT.update_saliva(h, frame=frame, saliva_style='thin', cam_obj=cam)
```

### 2. Double-Walled Hydrostatic Cortical J-Stomach + Gastric Juice Variety
```python
from bl_ext.blender_org.gulp import gulp_stomach as GS

h = GS.attach(stomach_mesh, bolus=bolus_obj,
              fluid_variety='amber_gastric',  # or 'fasting_clear', 'chyme_chunky'
              palette='natural',              # wall colour: 'natural' (default) or 'vivid'
              size_m=None,                    # optional target organ height in metres (default ~0.44m)
              f0=1, f1=240)
# h['landmarks'] gives cardia_local, pylorus_local, pool_floor_local
# After saving & reopening a scene, restore a handle with: h = GS.rebuild_handle_from_scene(stomach_mesh)
GS.bake(h)
# per frame (fill_depth auto-scales to 26% of lumen height if omitted):
GS.update_pool(h, frame=frame, variety='chyme_chunky')
GS.set_palette(h, 'vivid')   # switch the wall colour any time (or pass an (r, g, b) gain)
```

**Wall colour.** The default palette is `natural`: a brown-red wall matched to a natural frog-stomach reference, meant as a neutral base for a pink-red or orange-red grade in post. `vivid` is Gulp v2's original intense endoscopic crimson. Both are a per-channel gain in a `GULP_palette` Mix node just before Base Color on the mucosa and serosa materials, so the colour can also be changed by hand in the shader editor.

### 3. Esophagus + Bolus Schedule
```python
from bl_ext.blender_org.gulp import gulp_esophagus as GE

# Pass explicit mouth_exit/cardia_pt, OR pass rig=rig with mouth_exit=None, cardia_pt=None to derive from bones:
eso = GE.attach(bolus=bolus_obj, mouth_exit=(0.0, -0.035, 1.504), cardia_pt=(0.0, 0.008, 1.225), f0=1, f1=320)
sim = GE.simulate_peristaltic_bolus(n_frames=320, f_enter_pharynx=45, r_bolus=0.0064,
                                    hang_s=1.0, pharynx_s=0.6, transit_s=4.5)   # arrival = 44/30 + 1.0 + 0.6 + 4.5 s
for f in range(320):
    GE.key_peristalsis(eso, frame=f + 1, wave_pos=sim['wave_pos'][f], wave_amp=sim['wave_amp'][f],
                       sphincter_open=sim['sphincter_open'][f], epiglottis_fold=sim['epiglottis'][f])
GE.bake(eso)
```

## Notes & usage habits

- **Pose- & transform-invariant skin couplings**: `couple_neck_bulge`, `couple_belly_distension`, `couple_lower_belly_bulge`, `couple_chest_thump`, and `attach_burp` build their masks in `body_mesh` local rest space and place their modifiers before `ARMATURE`, so they work at any location, rotation, scale, or pose (standing, sitting, bent forward, lying in bed).
- **Scale & tilt safe gastric pool**: `GS.update_pool` auto-scales pool depth, ripples, bubbles, and cloth collision distances with organ scale (`0.25x` to `2x+`), keeps zero points outside the lumen at any tilt (upright, lying on back/side, upside down) and far from the world origin (`300 m+`), and uses deterministic bubble IDs (zero frame-to-frame bubble flicker).
- **Bake once, render many**: for multi-lane GPU renders, bake cloth once and distribute the baked `.blend` so every lane evaluates identical cloth frames.
- **Genesis 9**: tested on a raw Daz import (DAZ rig, as imported, nothing else applied) and on a Diffeomorphic MHX rig. Bone names are matched across both (`gulp_common.expand_bone_names`), and the classic tract (`gulp_swallow_tract.build`) fits itself to the character's head height. Genesis 8 bone names are matched too, but Genesis 8 is untested.
- **Clothes**: the skin couplings move the body's skin, and garments only follow the armature. `gulp_common.keep_clothes_outside(body)` keeps every garment on the rig outside the swollen skin.
- Per-frame calls (`update_pool`, `update_saliva`, `set_absorption_surge`, `eval_heartbeat`, `eval_burp`) are the caller's job; nothing installs frame handlers.

## Dependencies
- Blender 5.1+ (Cycles and EEVEE compatible)
- `numpy` (bundled with Blender)
- `gulp_contact_push.py` (included)

## License

GPL-3.0-or-later (see `LICENSE`). Copyright 2026 Phrenosynthe.

## Forks and improved versions

Improved versions, forks and ports are welcome and encouraged. The license lets you change and share Gulp freely, as long as what you
share stays under GPL-3.0-or-later with its source. Please carry the credit forward: Gulp by Phrenosynthe, written mostly by Gemini 4
Neon (Google), with the classic bulge module and an editor's pass by Claude (Anthropic).
