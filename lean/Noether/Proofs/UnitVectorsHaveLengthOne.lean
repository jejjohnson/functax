import Noether
import Noether.Generated.UnitVectorsHaveLengthOne

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: unit_vectors_have_length_one_is_zero stmt-hash=bc4ec23c5891
theorem unit_vectors_have_length_one_is_zero (lonlat0 : ℝ) (lonlat1 : ℝ) :
    ((((((Real.cos lonlat1) * (Real.cos lonlat0)) ^ (2 : ℕ)) + (((Real.cos lonlat1) * (Real.sin lonlat0)) ^ (2 : ℕ))) + ((Real.sin lonlat1) ^ (2 : ℕ))) - (1 : ℝ)) = (0 : ℝ) := by
  linear_combination Real.cos lonlat1 ^ 2 * Real.sin_sq_add_cos_sq lonlat0 +
    Real.sin_sq_add_cos_sq lonlat1

end Noether.Generated
