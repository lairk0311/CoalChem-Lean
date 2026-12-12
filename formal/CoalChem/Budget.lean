import CoalChem.Stationary

/-! V3.16. Annualized entry p, exit μ = 365/D, λ microsteps per year.
The two conditional flux equations are hypotheses; the numerical policy
comparison and the calibration of input data are separate from these lemmas. -/
namespace CoalChem.Finite
noncomputable section

/-- Eq. (9). A stationary two-state marginal satisfies balance of flows. -/
theorem duration_mass {p μ w m : ℝ} (hp : 0 < p) (hμ : 0 < μ) (hm : 0 < m)
    (flow : (1 - w) * (p / m) = w * (μ / m)) :
    w = p / (p + μ) := by
  rw [eq_div_iff (by positivity : 0 < p + μ).ne']
  field_simp at flow
  linarith

/-- D2. For a=(N-1)p/λ and b=(N/ρ-1)μ/λ, allow the possibility
that a revision opportunity in a crisis is not immediately effective. -/
theorem duration_rates {a b R C x y : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (reg : R = x + a * (C - R)) (cr : C = y + b * (R - C)) :
    R = x + a * (y - x) / (1 + a + b) ∧
    C = y - b * (y - x) / (1 + a + b) := by
  have h : C - R = (y - x) / (1 + a + b) := by
    rw [eq_div_iff (by positivity : 0 < 1 + a + b).ne']
    linarith
  constructor
  · rw [mul_div_assoc, ← h]
    exact reg
  · rw [mul_div_assoc, ← h]
    linarith

/-- D3. Separates pre-crisis preparedness and a residual difference in
conditional redraw probabilities, even with composition-dependent fees. -/
theorem crisis_carryover {b C₁ C₀ R₁ R₀ y₁ y₀ : ℝ} (hb : 0 ≤ b)
    (h₁ : C₁ = y₁ + b * (R₁ - C₁)) (h₀ : C₀ = y₀ + b * (R₀ - C₀)) :
    C₁ - C₀ = (b * (R₁ - R₀) + (y₁ - y₀)) / (1 + b) := by
  rw [eq_div_iff (by positivity : 0 < 1 + b).ne']
  linarith

/-- Recovery of the legacy carryover and V3.16 reference constants. -/
theorem duration_constants :
    (1/30 : ℝ) / (1/30 + 365/90) = 3/368 ∧
    ((7-1 : ℝ) * (365/90)) / (84 + (7-1) * (365/90)) = 73/325 ∧
    ((7-1 : ℝ) * (365/365)) / (100 + (7-1) * (365/365)) = 3/53 := by
  norm_num

/-- D4. The mixed contract spends its assigned envelope when a rate
satisfies the endogenous expected delivery equation. -/
theorem budget_split {B A θ s w K : ℝ} (h : s * w * K = (1 - θ) * (B - A)) :
    A + θ * (B - A) + w * s * K = B := by
  linarith

/-- A positive, nondecreasing quantity suffices for strict spending growth
under S2. No corresponding global monotonicity claim is made for S12. -/
theorem spending_growth {w s₁ s₂ K₁ K₂ : ℝ} (hw : 0 < w) (hs : 0 ≤ s₁)
    (hlt : s₁ < s₂) (hk : 0 < K₁) (hmono : K₁ ≤ K₂) :
    w * (s₁ * K₁) < w * (s₂ * K₂) := by
  apply mul_lt_mul_of_pos_left _ hw
  exact lt_of_lt_of_le (mul_lt_mul_of_pos_right hlt hk)
    (mul_le_mul_of_nonneg_left hmono (le_trans hs hlt.le))

/-- A hard annual ceiling holds pathwise if contracted tonnes do not exceed
the full-year nameplate and all other budget items have been reserved. -/
theorem cash_ceiling {B A F s Q K : ℝ} (hs : 0 ≤ s) (hQ : Q ≤ K)
    (h : A + F + s * K ≤ B) : A + F + s * Q ≤ B := by
  linarith [mul_le_mul_of_nonneg_left hQ hs]

/-- Equal annual expected envelopes remove the public funding term from a
pairwise comparison. S0 is not assigned fictitious spending. -/
theorem equal_budget_difference {a b B₁ B₂ L : ℝ} (h : B₁ = B₂) :
    (a - L * B₁) - (b - L * B₂) = a - b := by
  rw [h]
  ring

/-- D4. Break-even replacement value. -/
theorem value_break_even {v c e q f : ℝ} (hq : 0 < q) :
    0 ≤ (v - c - e) * q - f ↔ c + e + f / q ≤ v := by
  rw [add_comm (c + e), ← le_sub_iff_add_le, div_le_iff₀ hq]
  constructor <;> intro h <;> linarith

/-- Expected annual incremental supply is scaled by time in crisis. -/
theorem additional_tonnes (w η K C₁ C₀ : ℝ) :
    w * ((η * K + (1 - η) * K * C₁) - (η * K + (1 - η) * K * C₀)) =
    w * (1 - η) * K * (C₁ - C₀) := by ring

end
end CoalChem.Finite
