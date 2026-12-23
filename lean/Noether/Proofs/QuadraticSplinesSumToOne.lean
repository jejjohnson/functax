import Noether
import Noether.Generated.QuadraticSplinesSumToOne

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: quadratic_splines_sum_to_one_is_zero stmt-hash=bb054236f7d1
theorem quadratic_splines_sum_to_one_is_zero (x : ℝ) (hyp0 : x > ((-0.5) : ℝ)) (hyp1 : x ≤ (0.5 : ℝ)) (hyp2 : x < (0.5 : ℝ)) (hdom0 : ((2 : ℝ)) ≠ 0) :
    (((((0 : ℝ) + (if ((decide ((x - ((-1) : ℝ)) ≥ ((-1.5) : ℝ))) && (decide ((x - ((-1) : ℝ)) < (1.5 : ℝ)))) then ((((((0 : ℝ) + ((1 : ℝ) * ((if (decide ((((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (0 : ℝ)) > (0 : ℝ))) then (((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (0 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + (((-3) : ℝ) * ((if (decide ((((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (1 : ℝ)) > (0 : ℝ))) then (((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (1 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + ((3 : ℝ) * ((if (decide ((((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (2 : ℝ)) > (0 : ℝ))) then (((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (2 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + (((-1) : ℝ) * ((if (decide ((((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (3 : ℝ)) > (0 : ℝ))) then (((x - ((-1) : ℝ)) + (1.5 : ℝ)) - (3 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) / (2 : ℝ)) else (0 : ℝ))) + (if ((decide ((x - (0 : ℝ)) ≥ ((-1.5) : ℝ))) && (decide ((x - (0 : ℝ)) < (1.5 : ℝ)))) then ((((((0 : ℝ) + ((1 : ℝ) * ((if (decide ((((x - (0 : ℝ)) + (1.5 : ℝ)) - (0 : ℝ)) > (0 : ℝ))) then (((x - (0 : ℝ)) + (1.5 : ℝ)) - (0 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + (((-3) : ℝ) * ((if (decide ((((x - (0 : ℝ)) + (1.5 : ℝ)) - (1 : ℝ)) > (0 : ℝ))) then (((x - (0 : ℝ)) + (1.5 : ℝ)) - (1 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + ((3 : ℝ) * ((if (decide ((((x - (0 : ℝ)) + (1.5 : ℝ)) - (2 : ℝ)) > (0 : ℝ))) then (((x - (0 : ℝ)) + (1.5 : ℝ)) - (2 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + (((-1) : ℝ) * ((if (decide ((((x - (0 : ℝ)) + (1.5 : ℝ)) - (3 : ℝ)) > (0 : ℝ))) then (((x - (0 : ℝ)) + (1.5 : ℝ)) - (3 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) / (2 : ℝ)) else (0 : ℝ))) + (if ((decide ((x - (1 : ℝ)) ≥ ((-1.5) : ℝ))) && (decide ((x - (1 : ℝ)) < (1.5 : ℝ)))) then ((((((0 : ℝ) + ((1 : ℝ) * ((if (decide ((((x - (1 : ℝ)) + (1.5 : ℝ)) - (0 : ℝ)) > (0 : ℝ))) then (((x - (1 : ℝ)) + (1.5 : ℝ)) - (0 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + (((-3) : ℝ) * ((if (decide ((((x - (1 : ℝ)) + (1.5 : ℝ)) - (1 : ℝ)) > (0 : ℝ))) then (((x - (1 : ℝ)) + (1.5 : ℝ)) - (1 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + ((3 : ℝ) * ((if (decide ((((x - (1 : ℝ)) + (1.5 : ℝ)) - (2 : ℝ)) > (0 : ℝ))) then (((x - (1 : ℝ)) + (1.5 : ℝ)) - (2 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) + (((-1) : ℝ) * ((if (decide ((((x - (1 : ℝ)) + (1.5 : ℝ)) - (3 : ℝ)) > (0 : ℝ))) then (((x - (1 : ℝ)) + (1.5 : ℝ)) - (3 : ℝ)) else (0 : ℝ)) ^ (2 : ℕ)))) / (2 : ℝ)) else (0 : ℝ))) - (1 : ℝ)) = (0 : ℝ) := by
  -- the offset decides which truncated powers are switched on
  have inside : ∀ a b c d value : ℝ, a ≥ b → c < d →
      (if (decide (a ≥ b) && decide (c < d)) = true then value else 0) = value := by
    intro a b c d value low high
    simp only [low, high, decide_true, Bool.and_true, reduceIte]
  have on : ∀ e : ℝ, 0 < e → (if decide (e > 0) = true then e else 0) = e := by
    intro e he
    simp only [gt_iff_lt, he, decide_true, reduceIte]
  have off : ∀ e : ℝ, e ≤ 0 → (if decide (e > 0) = true then e else 0) = 0 := by
    intro e he
    simp only [gt_iff_lt, not_lt.mpr he, decide_false, Bool.false_eq_true, reduceIte]
  rw [inside (x - (-1)) (-1.5) (x - (-1)) 1.5 _ (by linarith) (by linarith),
    on (x - (-1) + 1.5 - 0) (by linarith),
    on (x - (-1) + 1.5 - 1) (by linarith),
    on (x - (-1) + 1.5 - 2) (by linarith),
    off (x - (-1) + 1.5 - 3) (by linarith),
    inside (x - 0) (-1.5) (x - 0) 1.5 _ (by linarith) (by linarith),
    on (x - 0 + 1.5 - 0) (by linarith),
    on (x - 0 + 1.5 - 1) (by linarith),
    off (x - 0 + 1.5 - 2) (by linarith),
    off (x - 0 + 1.5 - 3) (by linarith),
    inside (x - 1) (-1.5) (x - 1) 1.5 _ (by linarith) (by linarith),
    on (x - 1 + 1.5 - 0) (by linarith),
    off (x - 1 + 1.5 - 1) (by linarith),
    off (x - 1 + 1.5 - 2) (by linarith),
    off (x - 1 + 1.5 - 3) (by linarith)]
  ring

end Noether.Generated
