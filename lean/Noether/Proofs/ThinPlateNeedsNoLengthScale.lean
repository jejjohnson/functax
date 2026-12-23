import Noether
import Noether.Generated.ThinPlateNeedsNoLengthScale

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: thin_plate_needs_no_length_scale_is_zero stmt-hash=75a646dba41a
theorem thin_plate_needs_no_length_scale_is_zero (s : ℝ) (r : ℝ) (hyp0 : s > (0 : ℝ)) (hyp1 : r > (0 : ℝ)) (hdom0 : ((if (decide ((s * r) > (0 : ℝ))) then (s * r) else (1 : ℝ))) > 0) (hdom1 : ((if (decide (r > (0 : ℝ))) then r else (1 : ℝ))) > 0) (hdom2 : (s) > 0) :
    ((if (decide ((s * r) > (0 : ℝ))) then (((1 : ℝ) * ((if (decide ((s * r) > (0 : ℝ))) then (s * r) else (1 : ℝ)) ^ (2 : ℕ))) * (Real.log (if (decide ((s * r) > (0 : ℝ))) then (s * r) else (1 : ℝ)))) else (0 : ℝ)) - (((s ^ (2 : ℕ)) * (if (decide (r > (0 : ℝ))) then (((1 : ℝ) * ((if (decide (r > (0 : ℝ))) then r else (1 : ℝ)) ^ (2 : ℕ))) * (Real.log (if (decide (r > (0 : ℝ))) then r else (1 : ℝ)))) else (0 : ℝ))) + (((s * r) ^ (2 : ℕ)) * (Real.log s)))) = (0 : ℝ) := by
  have positive : 0 < s * r := mul_pos hyp0 hyp1
  simp only [gt_iff_lt, positive, hyp1, decide_true, reduceIte]
  rw [Real.log_mul hyp0.ne' hyp1.ne']
  ring

end Noether.Generated
