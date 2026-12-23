import Noether
import Noether.Generated.WendlandC4IsAtMostOne

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: wendland_c4_is_at_most_one_never_positive stmt-hash=81eb58ca4906
theorem wendland_c4_is_at_most_one_never_positive (r : ℝ) (hyp0 : r > (0 : ℝ)) (hyp1 : r ≤ (1 : ℝ)) (hdom0 : ((3 : ℝ)) ≠ 0) :
    ((if (decide (r < (1 : ℝ))) then (((((1 : ℝ) - r) ^ (6 : ℕ)) * ((((35 : ℝ) * (r ^ (2 : ℕ))) + ((18 : ℝ) * r)) + (3 : ℝ))) / (3 : ℝ)) else (0 : ℝ)) - (1 : ℝ)) ≤ (0 : ℝ) := by
  -- (1 − r)ⁿ (1 + n r + …) ≤ (1 − r)ⁿ (1 + r)ⁿ = (1 − r²)ⁿ ≤ 1
  have small : (1 - r ^ 2) ^ 6 ≤ 1 := by
    apply pow_le_one₀ <;> nlinarith
  have factors : (1 - r) ^ 6 * (1 + r) ^ 6 = (1 - r ^ 2) ^ 6 := by
    rw [← mul_pow]
    ring
  have series : (35 * r ^ 2 + 18 * r + 3) / 3 ≤ (1 + r) ^ 6 := by
    have : 0 < r := hyp0
    have : (1 + r) ^ 6 - (35 * r ^ 2 + 18 * r + 3) / 3 = 10 / 3 * r ^ 2 + 20 * r ^ 3 + 15 * r ^ 4 + 6 * r ^ 5 + r ^ 6 := by ring
    have : 0 ≤ 10 / 3 * r ^ 2 + 20 * r ^ 3 + 15 * r ^ 4 + 6 * r ^ 5 + r ^ 6 := by positivity
    linarith
  have start : 0 ≤ (1 - r) ^ 6 := by
    apply pow_nonneg
    linarith
  split
  · nlinarith [mul_le_mul_of_nonneg_left series start]
  · norm_num

end Noether.Generated
