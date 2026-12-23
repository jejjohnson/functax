import Noether
import Noether.Generated.HeightIsTheDistanceToTheCentre

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: height_is_the_distance_to_the_centre_is_zero stmt-hash=3129df6f4b53
theorem height_is_the_distance_to_the_centre_is_zero (radius : ℝ) (height : ℝ) (lonlat0 : ℝ) (lonlat1 : ℝ) (hyp0 : radius > (0 : ℝ)) (hyp1 : height > (0 : ℝ)) (hdom0 : ((Real.sqrt ((1 : ℝ) - ((0 : ℝ) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) ≠ 0) (hdom1 : (((1 : ℝ) - ((0 : ℝ) * ((Real.sin lonlat1) ^ (2 : ℕ))))) ≥ 0) :
    ((((((((radius / (Real.sqrt ((1 : ℝ) - ((0 : ℝ) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) + height) * (Real.cos lonlat1)) * (Real.cos lonlat0)) ^ (2 : ℕ)) + (((((radius / (Real.sqrt ((1 : ℝ) - ((0 : ℝ) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) + height) * (Real.cos lonlat1)) * (Real.sin lonlat0)) ^ (2 : ℕ))) + (((((radius / (Real.sqrt ((1 : ℝ) - ((0 : ℝ) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) * (1 : ℝ)) + height) * (Real.sin lonlat1)) ^ (2 : ℕ))) - ((radius + height) ^ (2 : ℕ))) = (0 : ℝ) := by
  simp only [zero_mul, sub_zero, Real.sqrt_one, div_one, mul_one]
  linear_combination (radius + height) ^ 2 * Real.cos lonlat1 ^ 2 *
      Real.sin_sq_add_cos_sq lonlat0 +
    (radius + height) ^ 2 * Real.sin_sq_add_cos_sq lonlat1

end Noether.Generated
