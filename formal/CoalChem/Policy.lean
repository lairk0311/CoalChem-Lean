import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Equations (3)–(5) and Appendix D4. All monetary values are in yuan,
capacity is in tonnes/year. The crisis comparisons assume zero premium,
so that the market and contract prices coincide.
-/
namespace CoalChem.Finite

/-- Common regular output and taxation cancel between the two strategies. -/
theorem regular_gap (price cost tax K fee F : ℝ) :
    ((price - cost - tax) * K + fee - F) - (price - cost - tax) * K = fee - F := by
  ring

/-- A tax credit conditional on signing changes regular incentives by dK.
This distinguishes the extension from uniform S5. -/
theorem signed_credit_gap (price cost tax d K F : ℝ) :
    ((price - cost - (tax - d)) * K - F) - (price - cost - tax) * K = d * K - F := by
  ring

/-- Equation (3), including the empty-composition convention. -/
noncomputable def capacityFee (budget K signed : ℝ) : ℝ :=
  if 0 < signed then budget * K / signed else budget

/-- Maintenance cost is proportional to capacity at a common rate f.
Weak dominance covers both the current-base and post-entry denominators. -/
theorem capacity_weak_dominance {f K total signed : ℝ}
    (hf : 0 ≤ f) (hK : 0 ≤ K) (hKt : K ≤ total) (hs : signed ≤ total) :
    f * K ≤ capacityFee (f * total) K signed := by
  unfold capacityFee
  split
  next h =>
    rw [le_div_iff₀ h, mul_right_comm f total K]
    exact mul_le_mul_of_nonneg_left hs (mul_nonneg hf hK)
  next => exact mul_le_mul_of_nonneg_left hKt hf

theorem fee_at_full_signature (f K : ℝ) {total : ℝ} (h : 0 < total) :
    capacityFee (f * total) K total = f * K := by
  rw [capacityFee, if_pos h, mul_right_comm, mul_div_cancel_right₀ _ h.ne']

/-- Delivery margin per unit of signed capacity, excluding the fixed fee and cost. -/
def margin (p c t s η : ℝ) := (1 - η) * (p - c - t) + s

def crisisGap (p c t s η K fee F : ℝ) := fee - F + K * margin p c t s η

theorem crisis_gap_eq (p c t s η K fee F : ℝ) :
    fee - F + K * (p - c - t + s - η * (p - c - t)) =
    crisisGap p c t s η K fee F := by
  unfold crisisGap margin
  ring

/-- A *common* tax cut affects only the difference between signed and
unsigned output. This is an incentive identity, not a welfare identity. -/
theorem matching_cut_iff (p c t s d : ℝ) {η : ℝ} (h : η < 1) :
    margin p c (t - d) 0 η = margin p c t s η ↔ d = s / (1 - η) := by
  rw [eq_div_iff (sub_pos.mpr h).ne']
  unfold margin
  constructor <;> intro he <;> linarith

theorem nonnegative_margin_iff (p c t s : ℝ) {η : ℝ} (h : η < 1) :
    0 ≤ margin p c t s η ↔ t ≤ p - c + s / (1 - η) := by
  rw [← sub_le_iff_le_add', le_div_iff₀ (sub_pos.mpr h)]
  unfold margin
  constructor <;> intro he <;> linarith

/-- The sign of the full project incentive additionally depends on fee and F. -/
theorem nonnegative_gap_iff (p c t s fee F : ℝ) {η K : ℝ} (h : η < 1) (hk : 0 < K) :
    0 ≤ crisisGap p c t s η K fee F ↔
    t ≤ p - c + (s + (fee - F) / K) / (1 - η) := by
  rw [← sub_le_iff_le_add', le_div_iff₀ (sub_pos.mpr h),
    ← sub_le_iff_le_add', le_div_iff₀ hk]
  unfold crisisGap margin
  constructor <;> intro he <;> linarith

/-- Exact fractions at the paper's displayed (rounded) price 5496.20. -/
theorem displayed_thresholds :
    (5496.20 - 4700 : ℝ) = 796.20 ∧
    (5496.20 - 4700 + 300 / (1 - 0.3) : ℝ) = 42867 / 35 ∧
    (1320 - 300 / (1 - 0.3) : ℝ) = 6240 / 7 ∧
    (5496.20 - 4700 - (11200000 / 8590000) / (1 - 0.3) : ℝ) ∈
      Set.Ioo 794.33 794.34 := by
  norm_num [Set.mem_Ioo]

end CoalChem.Finite
