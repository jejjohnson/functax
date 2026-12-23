import Noether
import Noether.Generated.EastNorthUpAreOrthonormal

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: east_north_up_are_orthonormal_is_zero stmt-hash=7df9ea49e790
theorem east_north_up_are_orthonormal_is_zero (lonlat0 : ℝ) (lonlat1 : ℝ) (u0 : ℝ) (u1 : ℝ) (u2 : ℝ) (v0 : ℝ) (v1 : ℝ) (v2 : ℝ) :
    (((((((u0 * ((fun x => -x) (Real.sin lonlat0))) + (u1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.cos lonlat0)))) + (u2 * ((Real.cos lonlat1) * (Real.cos lonlat0)))) * (((v0 * ((fun x => -x) (Real.sin lonlat0))) + (v1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.cos lonlat0)))) + (v2 * ((Real.cos lonlat1) * (Real.cos lonlat0))))) + ((((u0 * (Real.cos lonlat0)) + (u1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.sin lonlat0)))) + (u2 * ((Real.cos lonlat1) * (Real.sin lonlat0)))) * (((v0 * (Real.cos lonlat0)) + (v1 * (((fun x => -x) (Real.sin lonlat1)) * (Real.sin lonlat0)))) + (v2 * ((Real.cos lonlat1) * (Real.sin lonlat0)))))) + ((((u0 * (0 : ℝ)) + (u1 * (Real.cos lonlat1))) + (u2 * (Real.sin lonlat1))) * (((v0 * (0 : ℝ)) + (v1 * (Real.cos lonlat1))) + (v2 * (Real.sin lonlat1))))) - (((u0 * v0) + (u1 * v1)) + (u2 * v2))) = (0 : ℝ) := by
  beta_reduce
  linear_combination (u0 * v0 + u1 * v1 * Real.sin lonlat1 ^ 2 -
      (u1 * v2 + u2 * v1) * Real.sin lonlat1 * Real.cos lonlat1 +
      u2 * v2 * Real.cos lonlat1 ^ 2) * Real.sin_sq_add_cos_sq lonlat0 +
    (u1 * v1 + u2 * v2) * Real.sin_sq_add_cos_sq lonlat1

end Noether.Generated
