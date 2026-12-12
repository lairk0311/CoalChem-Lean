import CoalChem.Stationary

/-!
Exact bounds for S0 at varying tax (Appendix D in V3.15.1).
The V3.15 supplement calls this uniform all-year relief scenario S5.
Assumptions: the seven operating capacities of v3131_projects, β=10⁻⁶,
Fᵢ proportional to capacity with total 11.2 million yuan, N=7, λ=100,
p=1/6, η=0.3, zero premium, social cost 3700 and environmental damage
100 yuan/t. The crisis redraw probabilities can be arbitrary in [0,1].
-/
namespace CoalChem.Finite
noncomputable section

/-- The project capacities in units of 10,000 tonnes/year.
The two 100-unit projects have identical payoffs. -/
def weighted (g : ℝ → ℝ) : ℝ :=
  (400 * g 400 + 120 * g 120 + 108 * g 108 +
    200 * g 100 + 16 * g 16 + 15 * g 15) / 859

def regularRedraw (k : ℝ) : ℝ := fermi (-(11.2 * k / 859))

/-- A degree-four Taylor lower bound for exp, evaluated at x/8.
Taking its eighth power gives a rational upper bound on σ(-x). -/
private def polynomial (z : ℝ) := 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24

private theorem polynomial_le_exp {z : ℝ} (hz : 0 ≤ z) : polynomial z ≤ Real.exp z := by
  have ht := Real.sum_le_exp_of_nonneg hz 5
  norm_num [Finset.sum_range_succ, Nat.factorial] at ht
  unfold polynomial
  linarith

private theorem redraw_bound {k bound : ℝ} (hk : 0 ≤ k)
    (h : 1 / (1 + polynomial (11.2 * k / 859 / 8) ^ 8) < bound) :
    regularRedraw k < bound := by
  let x := 11.2 * k / 859
  have hx : 0 ≤ x / 8 := by unfold x; positivity
  have hp := polynomial_le_exp hx
  have h8 := pow_le_pow_left₀ (by unfold polynomial; positivity) hp 8
  rw [← Real.exp_nat_mul, show (↑(8 : ℕ) : ℝ) * (x / 8) = x by norm_num; ring] at h8
  apply lt_of_le_of_lt _ h
  unfold regularRedraw fermi
  rw [neg_neg]
  exact one_div_le_one_div_of_le (by positivity) (add_le_add_left h8 _)

/-- The rounding direction is outward for every individual upper bound. -/
theorem regular_redraw_cap : weighted regularRedraw < 0.117342 := by
  have h400 : regularRedraw 400 < 0.005428 :=
    redraw_bound (by norm_num) (by norm_num [polynomial])
  have h120 : regularRedraw 120 < 0.172989 :=
    redraw_bound (by norm_num) (by norm_num [polynomial])
  have h108 : regularRedraw 108 < 0.196528 :=
    redraw_bound (by norm_num) (by norm_num [polynomial])
  have h100 : regularRedraw 100 < 0.213521 :=
    redraw_bound (by norm_num) (by norm_num [polynomial])
  have h16 : regularRedraw 16 < 0.448035 :=
    redraw_bound (by norm_num) (by norm_num [polynomial])
  have h15 : regularRedraw 15 < 0.451262 :=
    redraw_bound (by norm_num) (by norm_num [polynomial])
  unfold weighted
  linarith

theorem crisis_redraw_cap (x : ℝ → ℝ) : weighted (fun k => fermi (x k)) ≤ 1 := by
  unfold weighted
  linarith [(fermi_range (x 400)).2, (fermi_range (x 120)).2,
    (fermi_range (x 108)).2, (fermi_range (x 100)).2, (fermi_range (x 16)).2,
    (fermi_range (x 15)).2]

/-- D2 and D3 at the baseline transition parameters. r and y are the
weighted regular and crisis *redraws*, not the conditional signed shares. -/
def overall (r y : ℝ) : ℝ := (1 - 1 / 7) * r + (1 / 7) * y

def inCrisis (r y : ℝ) : ℝ :=
  y - ((7 - 1) / 100) * (y - r) / (1 + ((7 - 1) / 100) * (1 + 1 / 6))

/-- Equations (12) and (14), in yuan/year. Maintenance and its externality
are both proportional to signed capacity (7 × (1.6M + 20k) = 11.34M). -/
def welfare (r y fiscal : ℝ) : ℝ :=
  (6500 - 3700 - 100) / 7 * 8590000 * (0.3 + (1 - 0.3) * inCrisis r y)
    - 11340000 * overall r y - 0.2 * fiscal

/-- These strict real-number bounds hold for every crisis payoff vector x,
even if the entire tax loss is waived in welfare accounting. -/
theorem uniform_relief_bounds (x : ℝ → ℝ) {fiscal : ℝ} (hf : 0 ≤ fiscal) :
    let r := weighted regularRedraw
    let y := weighted (fun k => fermi (x k))
    overall r y < 0.24344 ∧ inCrisis r y < 0.95051 ∧ welfare r y fiscal < 3195800000 := by
  dsimp only
  unfold welfare overall inCrisis
  norm_num
  have hr := regular_redraw_cap
  have hy := crisis_redraw_cap x
  constructor
  · linarith
  constructor <;> linarith

/-- For a saturated crisis incentive, the response to an additional
nonnegative incentive q is uniformly small, even for arbitrarily small q. -/
private theorem fermi_increment {x q : ℝ} (hx : 49 ≤ x) (hq : 0 ≤ q) :
    fermi (x + q) - fermi x ≤ q / 10000 := by
  have he : Real.exp (-x) ≤ 1 / 10000 := by
    rw [Real.exp_neg, ← one_div]
    apply one_div_le_one_div_of_le (by norm_num)
    have h49 := Real.pow_div_factorial_le_exp 49 (show (0 : ℝ) ≤ 49 by norm_num) 3
    apply le_trans _ (Real.exp_le_exp.mpr hx)
    norm_num [Nat.factorial] at h49
    linarith
  have hp : 0 < Real.exp (-x) := Real.exp_pos _
  have hq' : 0 < Real.exp (-q) := Real.exp_pos _
  have hnum : Real.exp (-x) - Real.exp (-x) * Real.exp (-q) ≤ q / 10000 := by
    have h := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (-q)) hp.le
    nlinarith [mul_le_mul_of_nonneg_right he hq]
  unfold fermi
  rw [neg_add, Real.exp_add, div_sub_div _ _ (by positivity) (by positivity)]
  rw [div_le_iff₀ (by positivity)]
  have hd := mul_le_mul_of_nonneg_left
    (show 1 ≤ (1 + Real.exp (-x) * Real.exp (-q)) * (1 + Real.exp (-x)) by
      nlinarith [mul_pos hp hq', mul_pos (mul_pos hp hq') hp])
    (show 0 ≤ q / 10000 by positivity)
  linarith

/-- βΔΠ in a crisis with baseline cost 3700 and common tax cut d. -/
def score (p d k : ℝ) : ℝ :=
  k / 100 * ((1 - 0.3) * (p - 3700 - (1320 - d)) - 1120 / 859)

/-- For the smallest baseline plant βΔΠ exceeds 49.80 even when the
displayed price 5496.20 is rounded down to 5496.19. -/
theorem baseline_saturation_error {p k : ℝ} (hp : 5496.19 ≤ p) (hk : 15 ≤ k) :
    (1 / 7) * Real.exp (-score p 0 k) < 3.4 / 10^23 := by
  have hscore : 49.8 ≤ score p 0 k := by
    unfold score
    nlinarith [mul_nonneg (sub_nonneg.mpr hk) (sub_nonneg.mpr hp)]
  have hx : 0 ≤ (49.8 : ℝ) / 128 := by norm_num
  have hp' := polynomial_le_exp hx
  have h128 := pow_le_pow_left₀ (by unfold polynomial; positivity) hp' 128
  rw [← Real.exp_nat_mul, show (↑(128 : ℕ) : ℝ) * (49.8 / 128) = 49.8 by norm_num] at h128
  rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_iff₀ (Real.exp_pos _)]
  apply lt_of_lt_of_le _ (mul_le_mul_of_nonneg_left
    (h128.trans (Real.exp_le_exp.mpr hscore)) (by positivity))
  norm_num [polynomial]

private theorem project_increment {p d k : ℝ} (hp : 5496 ≤ p) (hd : 0 ≤ d)
    (hk : 15 ≤ k) (ht : k ≤ 400) :
    fermi (score p d k) - fermi (score p 0 k) ≤ d / 3000 := by
  have hbase : 49 ≤ score p 0 k := by
    unfold score
    nlinarith [mul_nonneg (sub_nonneg.mpr hk) (sub_nonneg.mpr hp)]
  have hk' : 0 < k := by linarith
  rw [show score p d k = score p 0 k + k / 100 * 0.7 * d by unfold score; ring]
  apply le_trans (fermi_increment hbase (by positivity))
  nlinarith [mul_le_mul_of_nonneg_right ht hd]

def crisisRedraw (p d k : ℝ) : ℝ := fermi (score p d k)

private theorem average_increment {p d : ℝ} (hp : 5496 ≤ p) (hd : 0 ≤ d) :
    weighted (crisisRedraw p d) - weighted (crisisRedraw p 0) ≤ d / 3000 := by
  unfold weighted crisisRedraw
  linarith [project_increment (k := 400) hp hd (by norm_num) (by norm_num),
    project_increment (k := 120) hp hd (by norm_num) (by norm_num),
    project_increment (k := 108) hp hd (by norm_num) (by norm_num),
    project_increment (k := 100) hp hd (by norm_num) (by norm_num),
    project_increment (k := 16) hp hd (by norm_num) (by norm_num),
    project_increment (k := 15) hp hd (by norm_num) (by norm_num)]

/-- Even the regular-year component of foregone revenue suffices.
The remaining annual tax base (π_C Q_C) is nonnegative. -/
theorem positive_cut_lowers_welfare {p d Q : ℝ}
    (hp : 5496 ≤ p) (hd : 0 < d) (hQ : 0 ≤ Q) :
    welfare (weighted regularRedraw) (weighted (crisisRedraw p d))
        (d * ((1 - 1 / 7) * 8590000 + (1 / 7) * Q)) <
    welfare (weighted regularRedraw) (weighted (crisisRedraw p 0)) 0 := by
  unfold welfare overall inCrisis
  norm_num
  linarith [average_increment hp hd.le, mul_nonneg hd.le hQ]

end
end CoalChem.Finite
