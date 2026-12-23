import Noether
import Noether.Generated.WindGoesToCartesianAndBack

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: wind_goes_to_cartesian_and_back_is_zero stmt-hash=54a3896ffd25
theorem wind_goes_to_cartesian_and_back_is_zero (lonlat0 : ℝ) (lonlat1 : ℝ) (wind0 : ℝ) (wind1 : ℝ) (u0 : ℝ) (u1 : ℝ) :
    ((u0 * ((((((fun x => -x) (Real.sin lonlat0)) * ((wind0 * ((fun x => -x) (Real.sin lonlat0))) + (wind1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.cos lonlat0))))) + ((Real.cos lonlat0) * ((wind0 * (Real.cos lonlat0)) + (wind1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.sin lonlat0)))))) + ((0 : ℝ) * ((wind0 * (0 : ℝ)) + (wind1 * (Real.cos lonlat1))))) - wind0)) + (u1 * (((((((fun x => -x) (Real.sin lonlat1)) * (Real.cos lonlat0)) * ((wind0 * ((fun x => -x) (Real.sin lonlat0))) + (wind1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.cos lonlat0))))) + ((((fun x => -x) (Real.sin lonlat1)) * (Real.sin lonlat0)) * ((wind0 * (Real.cos lonlat0)) + (wind1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.sin lonlat0)))))) + ((Real.cos lonlat1) * ((wind0 * (0 : ℝ)) + (wind1 * (Real.cos lonlat1))))) - wind1))) = (0 : ℝ) := by
  beta_reduce
  linear_combination (u0 * wind0 + u1 * wind1 * Real.sin lonlat1 ^ 2) *
      Real.sin_sq_add_cos_sq lonlat0 +
    u1 * wind1 * Real.sin_sq_add_cos_sq lonlat1

end Noether.Generated
