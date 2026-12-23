import Noether
import Noether.Generated.WendlandC2IsAtMostOne

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: wendland_c2_is_at_most_one_never_positive stmt-hash=edb2917df3b2
theorem wendland_c2_is_at_most_one_never_positive (r : ℝ) (hyp0 : r > (0 : ℝ)) (hyp1 : r ≤ (1 : ℝ)) :
    ((if (decide (r < (1 : ℝ))) then ((((1 : ℝ) - r) ^ (4 : ℕ)) * (((4 : ℝ) * r) + (1 : ℝ))) else (0 : ℝ)) - (1 : ℝ)) ≤ (0 : ℝ) := by
  -- (1 − r)ⁿ (1 + n r + …) ≤ (1 − r)ⁿ (1 + r)ⁿ = (1 − r²)ⁿ ≤ 1
  have small : (1 - r ^ 2) ^ 4 ≤ 1 := by
    apply pow_le_one₀ <;> nlinarith
  have factors : (1 - r) ^ 4 * (1 + r) ^ 4 = (1 - r ^ 2) ^ 4 := by
    rw [← mul_pow]
    ring
  have series : 4 * r + 1 ≤ (1 + r) ^ 4 := by
    have : 0 < r := hyp0
    have : (1 + r) ^ 4 - (4 * r + 1) = 6 * r ^ 2 + 4 * r ^ 3 + r ^ 4 := by ring
    have : 0 ≤ 6 * r ^ 2 + 4 * r ^ 3 + r ^ 4 := by positivity
    linarith
  have start : 0 ≤ (1 - r) ^ 4 := by
    apply pow_nonneg
    linarith
  split
  · nlinarith [mul_le_mul_of_nonneg_left series start]
  · norm_num

end Noether.Generated
