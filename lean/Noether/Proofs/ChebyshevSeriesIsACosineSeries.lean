import Noether
import Noether.Generated.ChebyshevSeriesIsACosineSeries

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: chebyshev_series_is_a_cosine_series_is_zero stmt-hash=86549f62131e
theorem chebyshev_series_is_a_cosine_series_is_zero (angle : ℝ) (c0 : ℝ) (c1 : ℝ) (c2 : ℝ) (c3 : ℝ) (hdom0 : ((2 : ℝ)) ≠ 0) :
    ((((c0 + (((((2 : ℝ) * (Real.cos angle)) - (0 : ℝ)) / (2 : ℝ)) * ((c1 + (((2 : ℝ) * ((((2 : ℝ) * (Real.cos angle)) - (0 : ℝ)) / (2 : ℝ))) * ((c2 + (((2 : ℝ) * ((((2 : ℝ) * (Real.cos angle)) - (0 : ℝ)) / (2 : ℝ))) * ((c3 + (((2 : ℝ) * ((((2 : ℝ) * (Real.cos angle)) - (0 : ℝ)) / (2 : ℝ))) * (0 : ℝ))) - (0 : ℝ)))) - (0 : ℝ)))) - ((c3 + (((2 : ℝ) * ((((2 : ℝ) * (Real.cos angle)) - (0 : ℝ)) / (2 : ℝ))) * (0 : ℝ))) - (0 : ℝ))))) - ((c2 + (((2 : ℝ) * ((((2 : ℝ) * (Real.cos angle)) - (0 : ℝ)) / (2 : ℝ))) * ((c3 + (((2 : ℝ) * ((((2 : ℝ) * (Real.cos angle)) - (0 : ℝ)) / (2 : ℝ))) * (0 : ℝ))) - (0 : ℝ)))) - (0 : ℝ))) - c0) - ((((0 : ℝ) + (c1 * (Real.cos ((1 : ℝ) * angle)))) + (c2 * (Real.cos ((2 : ℝ) * angle)))) + (c3 * (Real.cos ((3 : ℝ) * angle))))) = (0 : ℝ) := by
  rw [one_mul, Real.cos_two_mul, Real.cos_three_mul]
  ring

end Noether.Generated
