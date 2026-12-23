import Noether
import Noether.Generated.SeaLevelIsTheEllipsoid

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: sea_level_is_the_ellipsoid_is_zero stmt-hash=5499a729c981
theorem sea_level_is_the_ellipsoid_is_zero (axis : ℝ) (flattening : ℝ) (lonlat0 : ℝ) (lonlat1 : ℝ) (hyp0 : axis > (0 : ℝ)) (hyp1 : flattening > (0 : ℝ)) (hyp2 : flattening < (1 : ℝ)) (hdom0 : ((Real.sqrt ((1 : ℝ) - ((flattening * ((2 : ℝ) - flattening)) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) ≠ 0) (hdom1 : (((1 : ℝ) - ((flattening * ((2 : ℝ) - flattening)) * ((Real.sin lonlat1) ^ (2 : ℕ))))) ≥ 0) (hdom2 : (((1 : ℝ) - flattening)) ≠ 0) :
    ((((((((axis / (Real.sqrt ((1 : ℝ) - ((flattening * ((2 : ℝ) - flattening)) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) + (0 : ℝ)) * (Real.cos lonlat1)) * (Real.cos lonlat0)) ^ (2 : ℕ)) + (((((axis / (Real.sqrt ((1 : ℝ) - ((flattening * ((2 : ℝ) - flattening)) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) + (0 : ℝ)) * (Real.cos lonlat1)) * (Real.sin lonlat0)) ^ (2 : ℕ))) + ((((((axis / (Real.sqrt ((1 : ℝ) - ((flattening * ((2 : ℝ) - flattening)) * ((Real.sin lonlat1) ^ (2 : ℕ)))))) * ((1 : ℝ) - (flattening * ((2 : ℝ) - flattening)))) + (0 : ℝ)) * (Real.sin lonlat1)) / ((1 : ℝ) - flattening)) ^ (2 : ℕ))) - (axis ^ (2 : ℕ))) = (0 : ℝ) := by
  have root := Real.sq_sqrt hdom1
  generalize √(1 - flattening * (2 - flattening) * Real.sin lonlat1 ^ 2) = q at root hdom0 ⊢
  -- 1 − e² = (1 − f)², so one factor 1 − f is left in z
  have squashed : (axis / q * (1 - flattening * (2 - flattening)) + 0) * Real.sin lonlat1 /
      (1 - flattening) = axis / q * (1 - flattening) * Real.sin lonlat1 := by
    rw [div_eq_iff hdom2]
    ring
  rw [squashed]
  have back : axis / q * q = axis := div_mul_cancel₀ _ hdom0
  generalize axis / q = n at back ⊢
  linear_combination n ^ 2 * Real.cos lonlat1 ^ 2 * Real.sin_sq_add_cos_sq lonlat0 +
    n ^ 2 * Real.sin_sq_add_cos_sq lonlat1 - n ^ 2 * root + (n * q + axis) * back

end Noether.Generated
