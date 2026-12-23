import Noether
import Noether.Generated.CubicSplineWeightsSumToOne

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: cubic_spline_weights_sum_to_one_is_zero stmt-hash=0f1df304b6e5
theorem cubic_spline_weights_sum_to_one_is_zero (t : ℝ) (hyp0 : t > (0 : ℝ)) (hyp1 : t ≤ (1 : ℝ)) (hyp2 : t < (1 : ℝ)) (hdom0 : ((6 : ℝ)) ≠ 0) :
    ((((((if ((decide ((t - ((-1) : ℝ)) ≥ ((-2) : ℝ))) && (decide ((t - ((-1) : ℝ)) < (2 : ℝ)))) then (((((((0 : ℝ) + ((1 : ℝ) * ((if (decide ((((t - ((-1) : ℝ)) + (2 : ℝ)) - (0 : ℝ)) > (0 : ℝ))) then (((t - ((-1) : ℝ)) + (2 : ℝ)) - (0 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - ((-1) : ℝ)) + (2 : ℝ)) - (1 : ℝ)) > (0 : ℝ))) then (((t - ((-1) : ℝ)) + (2 : ℝ)) - (1 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((6 : ℝ) * ((if (decide ((((t - ((-1) : ℝ)) + (2 : ℝ)) - (2 : ℝ)) > (0 : ℝ))) then (((t - ((-1) : ℝ)) + (2 : ℝ)) - (2 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - ((-1) : ℝ)) + (2 : ℝ)) - (3 : ℝ)) > (0 : ℝ))) then (((t - ((-1) : ℝ)) + (2 : ℝ)) - (3 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((1 : ℝ) * ((if (decide ((((t - ((-1) : ℝ)) + (2 : ℝ)) - (4 : ℝ)) > (0 : ℝ))) then (((t - ((-1) : ℝ)) + (2 : ℝ)) - (4 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) / (6 : ℝ)) else (0 : ℝ)) * ((((-1) : ℝ) - t) ^ (0 : ℕ))) + ((if ((decide ((t - (0 : ℝ)) ≥ ((-2) : ℝ))) && (decide ((t - (0 : ℝ)) < (2 : ℝ)))) then (((((((0 : ℝ) + ((1 : ℝ) * ((if (decide ((((t - (0 : ℝ)) + (2 : ℝ)) - (0 : ℝ)) > (0 : ℝ))) then (((t - (0 : ℝ)) + (2 : ℝ)) - (0 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - (0 : ℝ)) + (2 : ℝ)) - (1 : ℝ)) > (0 : ℝ))) then (((t - (0 : ℝ)) + (2 : ℝ)) - (1 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((6 : ℝ) * ((if (decide ((((t - (0 : ℝ)) + (2 : ℝ)) - (2 : ℝ)) > (0 : ℝ))) then (((t - (0 : ℝ)) + (2 : ℝ)) - (2 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - (0 : ℝ)) + (2 : ℝ)) - (3 : ℝ)) > (0 : ℝ))) then (((t - (0 : ℝ)) + (2 : ℝ)) - (3 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((1 : ℝ) * ((if (decide ((((t - (0 : ℝ)) + (2 : ℝ)) - (4 : ℝ)) > (0 : ℝ))) then (((t - (0 : ℝ)) + (2 : ℝ)) - (4 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) / (6 : ℝ)) else (0 : ℝ)) * (((0 : ℝ) - t) ^ (0 : ℕ)))) + ((if ((decide ((t - (1 : ℝ)) ≥ ((-2) : ℝ))) && (decide ((t - (1 : ℝ)) < (2 : ℝ)))) then (((((((0 : ℝ) + ((1 : ℝ) * ((if (decide ((((t - (1 : ℝ)) + (2 : ℝ)) - (0 : ℝ)) > (0 : ℝ))) then (((t - (1 : ℝ)) + (2 : ℝ)) - (0 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - (1 : ℝ)) + (2 : ℝ)) - (1 : ℝ)) > (0 : ℝ))) then (((t - (1 : ℝ)) + (2 : ℝ)) - (1 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((6 : ℝ) * ((if (decide ((((t - (1 : ℝ)) + (2 : ℝ)) - (2 : ℝ)) > (0 : ℝ))) then (((t - (1 : ℝ)) + (2 : ℝ)) - (2 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - (1 : ℝ)) + (2 : ℝ)) - (3 : ℝ)) > (0 : ℝ))) then (((t - (1 : ℝ)) + (2 : ℝ)) - (3 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((1 : ℝ) * ((if (decide ((((t - (1 : ℝ)) + (2 : ℝ)) - (4 : ℝ)) > (0 : ℝ))) then (((t - (1 : ℝ)) + (2 : ℝ)) - (4 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) / (6 : ℝ)) else (0 : ℝ)) * (((1 : ℝ) - t) ^ (0 : ℕ)))) + ((if ((decide ((t - (2 : ℝ)) ≥ ((-2) : ℝ))) && (decide ((t - (2 : ℝ)) < (2 : ℝ)))) then (((((((0 : ℝ) + ((1 : ℝ) * ((if (decide ((((t - (2 : ℝ)) + (2 : ℝ)) - (0 : ℝ)) > (0 : ℝ))) then (((t - (2 : ℝ)) + (2 : ℝ)) - (0 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - (2 : ℝ)) + (2 : ℝ)) - (1 : ℝ)) > (0 : ℝ))) then (((t - (2 : ℝ)) + (2 : ℝ)) - (1 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((6 : ℝ) * ((if (decide ((((t - (2 : ℝ)) + (2 : ℝ)) - (2 : ℝ)) > (0 : ℝ))) then (((t - (2 : ℝ)) + (2 : ℝ)) - (2 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + (((-4) : ℝ) * ((if (decide ((((t - (2 : ℝ)) + (2 : ℝ)) - (3 : ℝ)) > (0 : ℝ))) then (((t - (2 : ℝ)) + (2 : ℝ)) - (3 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) + ((1 : ℝ) * ((if (decide ((((t - (2 : ℝ)) + (2 : ℝ)) - (4 : ℝ)) > (0 : ℝ))) then (((t - (2 : ℝ)) + (2 : ℝ)) - (4 : ℝ)) else (0 : ℝ)) ^ (3 : ℕ)))) / (6 : ℝ)) else (0 : ℝ)) * (((2 : ℝ) - t) ^ (0 : ℕ)))) - (1 : ℝ)) = (0 : ℝ) := by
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
  rw [inside (t - (-1)) (-2) (t - (-1)) 2 _ (by linarith) (by linarith),
    on (t - (-1) + 2 - 0) (by linarith),
    on (t - (-1) + 2 - 1) (by linarith),
    on (t - (-1) + 2 - 2) (by linarith),
    on (t - (-1) + 2 - 3) (by linarith),
    off (t - (-1) + 2 - 4) (by linarith),
    inside (t - 0) (-2) (t - 0) 2 _ (by linarith) (by linarith),
    on (t - 0 + 2 - 0) (by linarith),
    on (t - 0 + 2 - 1) (by linarith),
    on (t - 0 + 2 - 2) (by linarith),
    off (t - 0 + 2 - 3) (by linarith),
    off (t - 0 + 2 - 4) (by linarith),
    inside (t - 1) (-2) (t - 1) 2 _ (by linarith) (by linarith),
    on (t - 1 + 2 - 0) (by linarith),
    on (t - 1 + 2 - 1) (by linarith),
    off (t - 1 + 2 - 2) (by linarith),
    off (t - 1 + 2 - 3) (by linarith),
    off (t - 1 + 2 - 4) (by linarith),
    inside (t - 2) (-2) (t - 2) 2 _ (by linarith) (by linarith),
    on (t - 2 + 2 - 0) (by linarith),
    off (t - 2 + 2 - 1) (by linarith),
    off (t - 2 + 2 - 2) (by linarith),
    off (t - 2 + 2 - 3) (by linarith),
    off (t - 2 + 2 - 4) (by linarith)]
  ring

end Noether.Generated
