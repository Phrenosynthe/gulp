# Changelog

## 2.0.1
- Packaging: the extension no longer changes `sys.path`. The modules import each other relatively, and scripts import them from the
  extension package (`from bl_ext.blender_org.gulp import gulp_tongue as GT`, see README).

## 2.0.0
- First public release as a Blender extension (Blender 5.1+).
- Modules: tongue and rear mouth, pharynx/epiglottis/esophagus with the external neck bulge, J-stomach with distension and belly coupling, BioFluidFX
  (gastric juices and saliva), digestion and dissolving, small and large intestine with absorption, beating heart, burp, cycle timeline, and the classic
  bulge (tract, bolus, skin).
- Esophagus: the bolus follows a schedule (`hang_s`, `pharynx_s`, `transit_s` in `surges` peristaltic pushes): it always reaches the stomach, at any bolus
  size, frame rate or character scale; the neck bulge is capped (`neck_bulge_cap`).
- Timeline: the stomach stays empty until the bolus reaches the cardia; its fill follows digestion; the esophagus and burp lengths default to their modules'.
- "Power absorbed" magic is an option (`power_absorbed=True`), off by default.
- Skin couplings (neck, belly, lower belly, chest, burp) work in the body's rest space at any location, rotation, scale or pose, and stop with an error
  when their mask comes out empty.
- Stomach: `size_m`, landmarks in the handle, `rebuild_handle_from_scene`, idempotent re-attach, scale- and tilt-safe gastric pool, flicker-free bubbles.
- Intestine: loops kept apart, the chyme bolus stays in the tube along its tangent.
- Tested on Genesis 9, both a raw Daz import (DAZ rig) and a Diffeomorphic MHX rig: bone names are matched across both
  (`gulp_common.expand_bone_names`), and the classic tract fits itself to the character's head height. Genesis 8: names matched, untested.
- `gulp_common.keep_clothes_outside(body)`: garments on the rig stay outside the skin when a coupling swells it.
