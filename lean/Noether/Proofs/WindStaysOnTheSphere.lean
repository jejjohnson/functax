import Noether
import Noether.Generated.WindStaysOnTheSphere

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: wind_stays_on_the_sphere_is_zero stmt-hash=24079144f488
theorem wind_stays_on_the_sphere_is_zero (lonlat0 : ℝ) (lonlat1 : ℝ) (wind0 : ℝ) (wind1 : ℝ) :
    (((((wind0 * ((fun x => -x) (Real.sin lonlat0))) + (wind1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.cos lonlat0)))) * ((Real.cos lonlat1) * (Real.cos lonlat0))) + (((wind0 * (Real.cos lonlat0)) + (wind1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.sin lonlat0)))) * ((Real.cos lonlat1) * (Real.sin lonlat0)))) + (((wind0 * (0 : ℝ)) + (wind1 * (Real.cos lonlat1))) * (Real.sin lonlat1))) = (0 : ℝ) := by
  beta_reduce
  linear_combination -wind1 * Real.sin lonlat1 * Real.cos lonlat1 *
    Real.sin_sq_add_cos_sq lonlat0

end Noether.Generated
