import Noether
import Noether.Generated.RotationTakesTheCentreToThePole

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: rotation_takes_the_centre_to_the_pole_is_zero stmt-hash=37b9c2e72e01
theorem rotation_takes_the_centre_to_the_pole_is_zero (centre0 : ℝ) (centre1 : ℝ) (u0 : ℝ) (u1 : ℝ) (u2 : ℝ) :
    ((((u0 * (((((fun x => -x) (Real.sin centre0)) * ((Real.cos centre1) * (Real.cos centre0))) + ((Real.cos centre0) * ((Real.cos centre1) * (Real.sin centre0)))) + ((0 : ℝ) * (Real.sin centre1)))) + (u1 * ((((((fun x => -x) (Real.sin centre1)) * (Real.cos centre0)) * ((Real.cos centre1) * (Real.cos centre0))) + ((((fun x => -x) (Real.sin centre1)) * (Real.sin centre0)) * ((Real.cos centre1) * (Real.sin centre0)))) + ((Real.cos centre1) * (Real.sin centre1))))) + (u2 * (((((Real.cos centre1) * (Real.cos centre0)) * ((Real.cos centre1) * (Real.cos centre0))) + (((Real.cos centre1) * (Real.sin centre0)) * ((Real.cos centre1) * (Real.sin centre0)))) + ((Real.sin centre1) * (Real.sin centre1))))) - u2) = (0 : ℝ) := by
  beta_reduce
  linear_combination (u2 * Real.cos centre1 ^ 2 -
      u1 * Real.sin centre1 * Real.cos centre1) * Real.sin_sq_add_cos_sq centre0 +
    u2 * Real.sin_sq_add_cos_sq centre1

end Noether.Generated
