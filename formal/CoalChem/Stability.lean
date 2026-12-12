import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Positivity

namespace CoalChem

/-- Derivative of the payoff difference on the demand-saturated branch. -/
noncomputable def saturatedPayoffGapSlope
    (p v D N x : ℝ) : ℝ :=
  -(p * v * D) / (N * x^2)

theorem saturated_payoff_gap_slope_negative
    {p v D N x : ℝ}
    (hp : 0 < p) (hv : 0 < v) (hD : 0 < D)
    (hN : 0 < N) (hx : 0 < x) :
    saturatedPayoffGapSlope p v D N x < 0 := by
  unfold saturatedPayoffGapSlope
  have hnum : 0 < p * v * D := by positivity
  have hden : 0 < N * x^2 := by positivity
  rw [neg_div]
  exact neg_neg_of_pos (div_pos hnum hden)

end CoalChem
