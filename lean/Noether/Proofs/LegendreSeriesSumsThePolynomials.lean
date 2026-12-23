import Noether
import Noether.Generated.LegendreSeriesSumsThePolynomials

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: legendre_series_sums_the_polynomials_is_zero stmt-hash=7d0882c19a85
theorem legendre_series_sums_the_polynomials_is_zero (t : ℝ) (c0 : ℝ) (c1 : ℝ) (c2 : ℝ) (c3 : ℝ) (hyp0 : t > ((-1) : ℝ)) (hyp1 : t ≤ (1 : ℝ)) (hdom0 : ((2 : ℝ)) ≠ 0) (hdom1 : ((3 : ℝ)) ≠ 0) :
    (((((c0 * (1 : ℝ)) + (c1 * (t + ((min (1 : ℝ) (max ((-1) : ℝ) t)) - t)))) + (c2 * (((((3 : ℝ) * (t + ((min (1 : ℝ) (max ((-1) : ℝ) t)) - t))) * (t + ((min (1 : ℝ) (max ((-1) : ℝ) t)) - t))) - (1 : ℝ)) / (2 : ℝ)))) + (c3 * (((((5 : ℝ) * (t + ((min (1 : ℝ) (max ((-1) : ℝ) t)) - t))) * (((((3 : ℝ) * (t + ((min (1 : ℝ) (max ((-1) : ℝ) t)) - t))) * (t + ((min (1 : ℝ) (max ((-1) : ℝ) t)) - t))) - (1 : ℝ)) / (2 : ℝ))) - ((2 : ℝ) * (t + ((min (1 : ℝ) (max ((-1) : ℝ) t)) - t)))) / (3 : ℝ)))) - (((((1 : ℝ) * c0) + (t * c1)) + ((((((3 : ℝ) * t) * t) - (1 : ℝ)) / (2 : ℝ)) * c2)) + ((((((5 : ℝ) * t) * (((((3 : ℝ) * t) * t) - (1 : ℝ)) / (2 : ℝ))) - ((2 : ℝ) * t)) / (3 : ℝ)) * c3))) = (0 : ℝ) := by
  rw [max_eq_right hyp0.le, min_eq_right hyp1, add_sub_cancel]
  ring

end Noether.Generated
