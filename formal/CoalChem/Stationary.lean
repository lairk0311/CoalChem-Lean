import Mathlib.Analysis.Complex.Exponential
import CoalChem.Policy

/-! Equations (3), (6), (8)–(11) and Appendix D1–D3. A step changes price first,
then selects one project uniformly. The project-level formulas require
composition-independent redraw probabilities, as in S0 and S5. -/
namespace CoalChem.Finite
noncomputable section

/-- Equation (3) spends exactly the cap over the signed projects whenever
their combined capacity is positive. -/
theorem fee_budget {I : Type} [Fintype I] (B : ℝ) (K : I → ℝ)
    (h : 0 < ∑ i, K i) :
    (∑ i, capacityFee B (K i) (∑ j, K j)) = B := by
  simp_rw [capacityFee, if_pos h]
  simp_rw [div_eq_mul_inv, ← Finset.sum_mul, ← Finset.mul_sum]
  rw [← div_eq_mul_inv, mul_div_cancel_right₀ _ h.ne']

/-- Equation (6) remains normalized even for a row with no transitions. -/
theorem jeffreys_row {l m h : ℝ} (hl : 0 ≤ l) (hm : 0 ≤ m) (hh : 0 ≤ h) :
    let d := (l + 0.5) + (m + 0.5) + (h + 0.5)
    (l + 0.5) / d + (m + 0.5) / d + (h + 0.5) / d = 1 := by
  dsimp only
  rw [← add_div, ← add_div, div_self (by positivity)]

/-- Equation (10) leaves any stationary annual price law invariant. -/
theorem microstep_preserves {X : Type} [Fintype X] [DecidableEq X]
    (π : X → ℝ) (T : X → X → ℝ) (m : ℝ)
    (hπ : ∀ y, (∑ x, π x * T x y) = π y) (y : X) :
    (∑ x, π x * ((if x = y then 1 else 0) +
      (T x y - (if x = y then 1 else 0)) / m)) = π y := by
  simp_rw [div_eq_mul_inv, mul_add, ← mul_assoc, mul_sub, Finset.sum_add_distrib,
    ← Finset.sum_mul, Finset.sum_sub_distrib, hπ]
  simp

/-- Section 3.3. After the price move to z', project i redraws its status.
The two target maps correspond to inserting or erasing i in the signed set.
Neither must change A, and distinct projects may lead to the same target.
Normalization needs no bounds on q, since q and 1-q sum to one. -/
theorem joint_transition_row_sum {X Z I : Type}
    [Fintype X] [DecidableEq X] [Fintype Z] [Fintype I] [Nonempty I]
    (T : Z → Z → ℝ) (q : X → Z → I → ℝ) (sign leave : X → I → X)
    (hT : ∀ z, (∑ z', T z z') = 1) (A : X) (z : Z) :
    (∑ z', ∑ A', T z z' / Fintype.card I *
      ∑ i, (q A z' i * (if A' = sign A i then 1 else 0) +
        (1 - q A z' i) * (if A' = leave A i then 1 else 0))) = 1 := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := by positivity
  refine Eq.trans ?_ (hT z)
  apply Finset.sum_congr rfl
  intro z' _
  rw [← Finset.mul_sum, Finset.sum_comm]
  simp [Finset.sum_add_distrib, mul_ite, div_mul_cancel₀ _ hn]

/-- D1. For a fixed strategy transition let U be its probability conditional
on a new regular price. The total probability of reaching that regular block
is independent of the source regular price and its internal transition row.
The identity row sums to one, as does each row of the annual regular matrix. -/
theorem regular_block_probability {l r h il ir ih : ℝ}
    (hrow : l + r + h = 1) (hid : il + ir + ih = 1)
    (p U : ℝ) {m : ℝ} (hm : 0 < m) :
    (il + ((1 - p) * l - il) / m) * U +
    (ir + ((1 - p) * r - ir) / m) * U +
    (ih + ((1 - p) * h - ih) / m) * U = (1 - p / m) * U := by
  rw [← add_mul, ← add_mul]
  congr 1
  rw [show h = 1 - l - r by linarith, show ih = 1 - il - ir by linarith]
  field_simp
  ring

/-- D1. Given equal transition mass into each target block for all
members of a source block, the pushforward of a stationary law is stationary.
In the article the projection maps (A,L/M/H) to (A,R) and (A,C) to (A,C). -/
theorem stationary_projection {X Y : Type} [Fintype X] [Fintype Y] [DecidableEq Y]
    (π : X → ℝ) (P : X → X → ℝ) (Q : Y → Y → ℝ) (f : X → Y)
    (hπ : ∀ y, (∑ x, π x * P x y) = π y)
    (block : ∀ x z, (∑ y, if f y = z then P x y else 0) = Q (f x) z)
    (z : Y) :
    (∑ b, (∑ x, if f x = b then π x else 0) * Q b z) =
      ∑ y, if f y = z then π y else 0 := by
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  calc
    _ = ∑ x, π x * Q (f x) z := by simp [ite_mul]
    _ = ∑ x, ∑ y, if f y = z then π x * P x y else 0 := by
      simp_rw [← block, Finset.mul_sum, mul_ite, mul_zero]
    _ = _ := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro y _
      by_cases h : f y = z <;> simp [h, hπ]

/-- The R→C and C→R fluxes have the same microstep denominator. -/
theorem crisis_mass {p w m : ℝ} (hp : 0 ≤ p) (hm : 0 < m)
    (flow : (1 - w) * (p / m) = w * (1 / m)) :
    w = p / (1 + p) := by
  field_simp at flow
  rw [eq_div_iff (by positivity : (1 + p) ≠ 0)]
  linarith

def fermi (x : ℝ) := 1 / (1 + Real.exp (-x))

theorem fermi_complement (x : ℝ) : fermi x + fermi (-x) = 1 := by
  unfold fermi
  rw [neg_neg, Real.exp_neg]
  have hx := Real.exp_pos x
  field_simp
  ring

theorem fermi_range (x : ℝ) : 0 < fermi x ∧ fermi x < 1 := by
  unfold fermi
  constructor
  · positivity
  · rw [div_lt_iff₀ (by positivity : 0 < 1 + Real.exp (-x))]
    linarith [Real.exp_pos (-x)]

/-- D2. Stationary expectation of the signed indicator after one redraw.
w is the stationary crisis mass and u the probability of selecting i. -/
theorem signing_identity {P r c w u : ℝ} (hu : 0 < u)
    (balance : P = (1 - u) * P + u * ((1 - w) * r + w * c)) :
    P = (1 - w) * r + w * c := by
  apply mul_left_cancel₀ hu.ne'
  linarith

theorem conditional_complement {R C r c w : ℝ}
    (h : (1 - w) * R + w * C = (1 - w) * r + w * c) :
    (1 - w) * (R - r) = w * (c - C) := by linarith

/-- D2.1. Replacing the crisis redraw by one introduces a positive
error for finite x and w>0. The exponential is an upper bound. -/
theorem saturation_error (r x : ℝ) {w : ℝ} (hw : 0 ≤ w) :
    0 ≤ ((1 - w) * r + w) - ((1 - w) * r + w * fermi x) ∧
    ((1 - w) * r + w) - ((1 - w) * r + w * fermi x) ≤ w * Real.exp (-x) := by
  rw [show ((1 - w) * r + w) - ((1 - w) * r + w * fermi x) =
    w * (1 - fermi x) by ring]
  refine ⟨mul_nonneg hw (sub_nonneg.mpr (fermi_range x).2.le), ?_⟩
  apply mul_le_mul_of_nonneg_left _ hw
  unfold fermi
  rw [sub_le_comm, le_div_iff₀ (by positivity : 0 < 1 + Real.exp (-x))]
  nlinarith [sq_nonneg (Real.exp (-x))]

/-- Rewriting a conditional one-step balance into its flux form.
The transition into the other state has probability q/m in reversed time.
The two-state stationary price chain is reversible. -/
theorem conditional_flux {n m q own other redraw : ℝ} (hn : 0 < n) (hm : 0 < m)
    (h : own = (1 - 1 / n) * ((1 - q / m) * own + q / m * other) + redraw / n) :
    own = redraw + (n - 1) / m * q * (other - own) := by
  field_simp at h ⊢
  linarith

/-- D3. Exact conditional probabilities, including nonzero regular carryover.
a = (N-1)/λ, p = annual crisis-entry probability. The linearity permits
capacity-weighted averages as well as individual project probabilities. -/
theorem conditional_rates {a p R C r c : ℝ} (ha : 0 ≤ a) (hp : 0 ≤ p)
    (hR : R = r + a * p * (C - R)) (hC : C = c + a * (R - C)) :
    C = c - a * (c - r) / (1 + a * (1 + p)) ∧
    R = r + a * p * (c - r) / (1 + a * (1 + p)) := by
  have hd : 0 < 1 + a * (1 + p) := by positivity
  have h : C - R = (c - r) / (1 + a * (1 + p)) := by
    rw [eq_div_iff hd.ne']
    linarith
  constructor
  · rw [mul_div_assoc, ← h]
    linarith
  · rw [mul_div_assoc, ← h]
    exact hR

end
end CoalChem.Finite
