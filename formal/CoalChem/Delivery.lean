import CoalChem.Budget
import CoalChem.Excise

/-!
V3.16, Appendix D. The regular redraw is common to S0 and S2.
Scores below use 10,000 tonnes/year, β = 10⁻⁶, η = 0.6, t = 1320,
private cost 3700, and total maintenance of 11.2 million yuan/year.
The weighted capacities are defined in CoalChem.Excise.
-/
namespace CoalChem.Finite
noncomputable section

def deliveryScore (p s k : ℝ) :=
  (k / 100) * ((1 - 0.6) * (p - 3700 - 1320) + s - 1120 / 859)

/-- Even the smallest plant is already on the upper plateau of the
crisis redraw curve. The lower bound uses 65/24 ≤ exp 1. -/
theorem reference_redraw_tail {p k : ℝ} (hp : 5496 ≤ p) (hk : 15 ≤ k) :
    1 - fermi (deliveryScore p 0 k) < 1 / 10^12 := by
  have hx : 28 ≤ deliveryScore p 0 k := by
    unfold deliveryScore
    nlinarith [mul_nonneg (sub_nonneg.mpr hk) (sub_nonneg.mpr hp)]
  have h : (65:ℝ)/24 ≤ Real.exp 1 := by
    have H := Real.sum_le_exp_of_nonneg (by norm_num : (0:ℝ) ≤ 1) 5
    norm_num [Finset.sum_range_succ, Nat.factorial] at H
    linarith
  have h28 := pow_le_pow_left₀ (by positivity) h 28
  rw [← Real.exp_nat_mul, show (↑(28:ℕ):ℝ) * 1 = 28 by norm_num] at h28
  have hg := h28.trans (Real.exp_le_exp.mpr hx)
  have hf := fermi_complement (deliveryScore p 0 k)
  rw [show 1 - fermi (deliveryScore p 0 k) = fermi (-deliveryScore p 0 k) by linarith]
  unfold fermi
  rw [neg_neg, div_lt_div_iff₀ (by positivity) (by positivity)]
  linarith

private theorem plant_gap {p k s : ℝ} (hp : 5496 ≤ p) (hk : 15 ≤ k) (hs : 0 ≤ s) :
    0 ≤ fermi (deliveryScore p s k) - fermi (deliveryScore p 0 k) ∧
    fermi (deliveryScore p s k) - fermi (deliveryScore p 0 k) ≤ 1 / 10^12 := by
  constructor
  · apply sub_nonneg.mpr
    unfold fermi
    apply one_div_le_one_div_of_le (by positivity)
    apply add_le_add_left
    apply Real.exp_le_exp.mpr
    unfold deliveryScore
    nlinarith [mul_nonneg (by linarith : 0 ≤ k) hs]
  · linarith [reference_redraw_tail hp hk, (fermi_range (deliveryScore p s k)).2]

/-- A bound uniform in the nonnegative S2 rate, aggregated over all seven plants. -/
theorem delivery_redraw_bound {p s : ℝ} (hp : 5496 ≤ p) (hs : 0 ≤ s) :
    let δ := weighted (fun k => fermi (deliveryScore p s k)) -
             weighted (fun k => fermi (deliveryScore p 0 k))
    0 ≤ δ ∧ δ ≤ 1 / 10^12 := by
  have h₁ := plant_gap hp (by norm_num : (15:ℝ) ≤ 400) hs
  have h₂ := plant_gap hp (by norm_num : (15:ℝ) ≤ 120) hs
  have h₃ := plant_gap hp (by norm_num : (15:ℝ) ≤ 108) hs
  have h₄ := plant_gap hp (by norm_num : (15:ℝ) ≤ 100) hs
  have h₅ := plant_gap hp (by norm_num : (15:ℝ) ≤ 16) hs
  have h₆ := plant_gap hp (by norm_num : (15:ℝ) ≤ 15) hs
  dsimp [weighted]
  constructor <;> linarith

/-- With unchanged regular redraw, the increase in C cannot exceed δ.
a = 6/(30*84), b = 6*365/(90*84). -/
theorem delivery_share_bound {δ R C : ℝ} (h : 0 ≤ δ ∧ δ ≤ 1 / 10^12)
    (reg : R = 6/(30*84) * (C-R)) (cr : C = δ + (6*365)/(90*84) * (R-C)) :
    0 ≤ R ∧ 0 ≤ C ∧ C ≤ 1 / 10^12 := by
  obtain ⟨hl, hu⟩ := h
  constructor
  · linarith
  constructor <;> linarith

/-- S2 cannot cover even the funding cost of its administration. Variables
R and C denote changes from S0; Φ is the annual expected fiscal cost.
Assumes the stationary conditional equations in the statement. -/
theorem delivery_below_zero {p s R C Φ : ℝ} (hp : 5496 ≤ p) (hs : 0 ≤ s)
    (hadm : 200000 ≤ Φ)
    (reg : R = 6/(30*84) * (C-R))
    (cr : C = weighted (fun k => fermi (deliveryScore p s k)) -
              weighted (fun k => fermi (deliveryScore p 0 k)) +
              (6*365)/(90*84) * (R-C)) :
    (3/368) * 2700 * 0.4 * 8590000 * C < 0.0001 ∧
    (3/368) * 2700 * 0.4 * 8590000 * C -
      11340000 * ((365/368)*R + (3/368)*C) - 0.2 * Φ < 0 := by
  obtain ⟨hr, hc, hu⟩ := delivery_share_bound (delivery_redraw_bound hp hs) reg cr
  constructor <;> linarith

/-- General welfare identity when only pre-crisis availability differs
and both conditional redraws are identical in a crisis. -/
theorem carryover_value (π v η K χ F L B R C : ℝ) (h : C = χ * R) :
    π*v*(1-η)*K*C - F*((1-π)*R+π*C) - L*B =
      (π*v*(1-η)*K*χ - F*(1-π+π*χ))*R - L*B := by
  rw [h]
  ring

/-- Absolute physical ceiling of S2 with the reference clocks, upkeep,
project sizes and η=0.6. Even *arbitrary* crisis redraw scores cannot
reach 95% of nameplate. Does not require the positive reference margin. -/
theorem delivery_service_cap {R C : ℝ} (score : ℝ → ℝ)
    (reg : R = weighted regularRedraw + 6/(30*84) * (C-R))
    (cr : C = weighted (fun k => fermi (score k)) + (6*365)/(90*84) * (R-C)) :
    0.6 + 0.4*C < 0.92085 := by
  linarith [regular_redraw_cap, crisis_redraw_cap score]

end
end CoalChem.Finite
