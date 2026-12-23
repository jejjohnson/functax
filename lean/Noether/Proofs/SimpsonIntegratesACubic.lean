import Noether
import Noether.Generated.SimpsonIntegratesACubic

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: simpson_integrates_a_cubic_is_zero stmt-hash=92c37e4557b5
theorem simpson_integrates_a_cubic_is_zero (start : ℝ) (h : ℝ) (hyp0 : h > (0 : ℝ)) (hdom0 : ((6 : ℝ)) ≠ 0) (hdom1 : (((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ))))) ≠ 0) (hdom2 : ((((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))) * ((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ)))))) ≠ 0) (hdom3 : (((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ))))) ≠ 0) :
    (((4 : ℝ) * (((((0 : ℝ) + (((((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))) + ((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ))))) / (6 : ℝ)) * ((2 : ℝ) - (((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ)))) / ((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))))))) * ((start + (h * (0 : ℝ))) ^ (3 : ℕ))) + (((0 : ℝ) + ((((((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))) + ((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ))))) / (6 : ℝ)) * ((((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))) + ((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ))))) ^ (2 : ℕ))) / (((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))) * ((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ))))))) * ((start + (h * (1 : ℝ))) ^ (3 : ℕ)))) + (((0 : ℝ) + (((((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))) + ((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ))))) / (6 : ℝ)) * ((2 : ℝ) - (((start + (h * (1 : ℝ))) - (start + (h * (0 : ℝ)))) / ((start + (h * (2 : ℝ))) - (start + (h * (1 : ℝ)))))))) * ((start + (h * (2 : ℝ))) ^ (3 : ℕ))))) - (((start + (h * (2 : ℝ))) ^ (4 : ℕ)) - ((start + (h * (0 : ℝ))) ^ (4 : ℕ)))) = (0 : ℝ) := by
  have left : start + h * 1 - (start + h * 0) = h := by ring
  have right : start + h * 2 - (start + h * 1) = h := by ring
  have : h ≠ 0 := hyp0.ne'
  rw [left, right]
  field_simp
  ring

end Noether.Generated
