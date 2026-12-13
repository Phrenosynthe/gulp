"""gulp_timeline.py -- Tunable Multi-Phase Cycle Scheduler for the Gulp Plugin
(Blender 5.1+ -- Gemini 4 Neon, Dec 2, 2026).

Makes the speed, duration, starting progress, and overlap of EVERY biomechanical phase in Gulp
independently tunable from a single clean dataclass/object:
  1. Mouth entry (`mouth_s`, `speed_mouth`)
  2. Swallow & esophageal peristalsis (`esophagus_s`, `speed_esophagus`)
  3. Stomach digestion/dissolving (`digest_s`, `digest_start`..`digest_end`, `speed_digest`)
  4. Optional post-digestion / sleep burp (`burp_at_s`, `burp_dur_s`, `burp_preset`)
  5. Small intestine absorption & red bio-electric power surge (`small_intestine_s`, `speed_small`)
  6. Large intestine solidification & progression (`large_intestine_s`, `speed_large`)
  7. Optional night-to-morning time-lapse lighting factor (`dawn_start_s`, `dawn_dur_s`)

Example (a character digesting a swallowed snake in bed, 25.0s night-to-morning):
    tl = GulpCycleTimeline(
        mouth_s=0.0,
        esophagus_s=0.0,
        digest_s=10.0,
        digest_start=0.50,
        digest_end=1.00,
        burp_at_s=10.0,
        burp_dur_s=1.50,
        burp_preset='casual_open',
        small_intestine_s=10.0,
        large_intestine_s=5.0,
        dawn_start_s=20.0,
        dawn_dur_s=5.0,
    )
    st = tl.eval(t_s)
"""
from dataclasses import dataclass
from . import gulp_common as GC
from .gulp_common import smoothstep as _sm


@dataclass
class GulpCycleTimeline:
    # Base durations (seconds) for each sequential stage (0.0 skips that stage cleanly!)
    mouth_s: float = 1.0
    esophagus_s: float | None = None   # None = the esophagus schedule's own length (hang + pharynx + transit, gulp_common)
    digest_s: float = 10.0
    small_intestine_s: float = 10.0
    large_intestine_s: float = 5.0

    # Digestion start/end progress (e.g. 0.50 -> 1.00 when cutting in mid-digestion!)
    digest_start: float = 0.0
    digest_end: float = 1.0

    # Optional burp cue (None = disabled; float = seconds relative to start of timeline)
    burp_at_s: float | None = None
    burp_dur_s: float | None = None    # None = the preset's own duration (gulp_burp BURP_PRESETS); real time, not scaled by speed
    burp_preset: str = 'casual_open'

    # Optional time-lapse lighting transition (e.g. morning light coming in over final 5s)
    dawn_start_s: float | None = None
    dawn_dur_s: float = 5.0

    # Independent speed multipliers (>1.0 = faster / shorter, <1.0 = slower / longer)
    speed_scale: float = 1.0
    speed_mouth: float = 1.0
    speed_esophagus: float = 1.0
    speed_digest: float = 1.0
    speed_small: float = 1.0
    speed_large: float = 1.0

    # Stomach distension once the bolus is in (0 = empty, before it arrives)
    distension_peak: float = 0.86

    # Internal split point in `gulp_intestine.set_absorption_surge` between small & large intestine
    colon_split_u: float = 0.58

    def __post_init__(self):
        if self.esophagus_s is None:
            self.esophagus_s = GC.ESO_HANG_S + GC.ESO_PHARYNX_S + GC.ESO_TRANSIT_S
        if self.burp_dur_s is None:
            try:
                from .gulp_burp import BURP_PRESETS
                self.burp_dur_s = float(BURP_PRESETS.get(self.burp_preset, BURP_PRESETS['casual_open'])['duration_s'])
            except Exception:
                self.burp_dur_s = 1.35

    def _eff(self, base_s, phase_speed):
        if base_s <= 0.0:
            return 0.0
        return float(base_s) / max(1e-4, float(self.speed_scale) * float(phase_speed))

    @property
    def boundaries(self):
        t0 = 0.0
        t_mouth = t0 + self._eff(self.mouth_s, self.speed_mouth)
        t_eso = t_mouth + self._eff(self.esophagus_s, self.speed_esophagus)
        t_dig = t_eso + self._eff(self.digest_s, self.speed_digest)
        t_si = t_dig + self._eff(self.small_intestine_s, self.speed_small)
        t_li = t_si + self._eff(self.large_intestine_s, self.speed_large)
        return dict(
            t0=t0, t_mouth=t_mouth, t_eso=t_eso, t_dig=t_dig, t_si=t_si, t_li=t_li,
            total_s=t_li,
        )

    @property
    def total_duration_s(self):
        return self.boundaries['total_s']

    def total_frames(self, fps=30):
        return max(1, int(round(self.total_duration_s * float(fps))))

    def eval(self, t_s):
        b = self.boundaries
        t = max(0.0, float(t_s))

        # 1. Mouth & esophagus progress
        d_m = max(1e-6, b['t_mouth'] - b['t0'])
        d_e = max(1e-6, b['t_eso'] - b['t_mouth'])
        mouth_u = 1.0 if self.mouth_s <= 0.0 else _sm((t - b['t0']) / d_m)
        eso_u = 1.0 if self.esophagus_s <= 0.0 else _sm((t - b['t_mouth']) / d_e)

        # 2. Stomach digestion progress (`digest_start` -> `digest_end`)
        d_d = max(1e-6, b['t_dig'] - b['t_eso'])
        if self.digest_s <= 0.0:
            dig_u = 1.0
        elif t <= b['t_eso']:
            dig_u = 0.0
        elif t >= b['t_dig']:
            dig_u = 1.0
        else:
            # Smooth yet steady progression so dissolution reads continuously from start to end
            lin = (t - b['t_eso']) / d_d
            dig_u = 0.72 * lin + 0.28 * _sm(lin)
        digest_progress = self.digest_start + (self.digest_end - self.digest_start) * dig_u

        # 3. Burp cue (scaled with global speed_scale if specified)
        burp_local_s = -1.0
        burp_active = False
        if self.burp_at_s is not None:
            t_b = float(self.burp_at_s) / max(1e-4, float(self.speed_scale))
            if t_b <= t <= (t_b + float(self.burp_dur_s)):
                burp_local_s = t - t_b
                burp_active = True

        # 4. Small & large intestine progress mapped cleanly into `u_total` in [0.0, 0.98]
        d_si = max(1e-6, b['t_si'] - b['t_dig'])
        d_li = max(1e-6, b['t_li'] - b['t_si'])
        small_u = 0.0
        large_u = 0.0
        lower_active = False
        lower_u = 0.0
        if t >= b['t_dig']:
            lower_active = True
            if t < b['t_si'] and self.small_intestine_s > 0.0:
                lin_s = (t - b['t_dig']) / d_si
                small_u = 0.78 * lin_s + 0.22 * _sm(lin_s)
                lower_u = 0.01 + (self.colon_split_u - 0.01) * small_u
            else:
                small_u = 1.0
                if self.large_intestine_s > 0.0:
                    lin_l = min(1.0, (t - b['t_si']) / d_li)
                    large_u = 0.80 * lin_l + 0.20 * _sm(lin_l)
                else:
                    large_u = 1.0
                lower_u = self.colon_split_u + (0.98 - self.colon_split_u) * large_u

        # 5. Stomach distension (editor's pass, Dec 6: it used to start at 0.86 at t=0, full before anything was swallowed!)
        # Empty until the bolus reaches the cardia at the end of the esophagus phase, then fills over ~0.6 s; eases down as the
        # snack liquefies (on the absolute digest progress, so a cut that starts mid-digestion starts at the matching level),
        # drops ~0.07 during the sleep burp, then drains across the small intestine!
        if self.mouth_s <= 0.0 and self.esophagus_s <= 0.0:
            fill = 1.0
        else:
            fill = _sm((t - (b['t_eso'] - 0.35)) / 0.6)
        st_dig = float(self.distension_peak) - 0.28 * _sm(digest_progress)
        burp_drop = 0.0
        if self.burp_at_s is not None:
            t_b = float(self.burp_at_s) / max(1e-4, float(self.speed_scale))
            burp_drop = 0.07 * _sm((t - (t_b + 0.25)) / 0.55)
        st_drain = 1.0 - 0.86 * _sm(small_u / 0.85)
        stomach_distension = fill * max(0.06, (st_dig - burp_drop) * st_drain)

        # 6. Night-to-morning dawn factor
        dawn_fac = 0.0
        if self.dawn_start_s is not None:
            t_dw = float(self.dawn_start_s) / max(1e-4, float(self.speed_scale))
            d_dw = max(1e-4, float(self.dawn_dur_s) / max(1e-4, float(self.speed_scale)))
            dawn_fac = _sm((t - t_dw) / d_dw)

        # Phase label
        if t < b['t_mouth']:
            phase = 'mouth_entry'
        elif t < b['t_eso']:
            phase = 'esophagus'
        elif t < b['t_dig']:
            phase = 'stomach_digest'
        elif t < b['t_si']:
            phase = 'small_intestine_surge'
        else:
            phase = 'large_intestine_dawn'

        return dict(
            t_s=t,
            phase=phase,
            mouth_u=mouth_u,
            eso_u=eso_u,
            dig_u=dig_u,
            digest_progress=float(digest_progress),
            burp_local_s=float(burp_local_s),
            burp_active=bool(burp_active),
            burp_preset=self.burp_preset,
            lower_active=bool(lower_active),
            lower_u=float(lower_u),
            small_u=float(small_u),
            large_u=float(large_u),
            stomach_distension=float(stomach_distension),
            dawn_fac=float(dawn_fac),
        )
