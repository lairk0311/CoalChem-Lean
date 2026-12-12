import CoalChem
import Lean.Util.CollectAxioms

/-! Run after building with "lake env lean Audit.lean". Check the listed
CoalChem theorems, including the dependencies of private helper lemmas. -/

open CoalChem CoalChem.Finite
open Lean in
run_cmd do
  let results := [
    ``zero_is_stationary,
    ``one_is_stationary,
    ``saturated_payoff_gap_slope_negative,
    ``regular_gap,
    ``signed_credit_gap,
    ``capacity_weak_dominance,
    ``fee_at_full_signature,
    ``crisis_gap_eq,
    ``matching_cut_iff,
    ``nonnegative_margin_iff,
    ``nonnegative_gap_iff,
    ``displayed_thresholds,
    ``fee_budget,
    ``jeffreys_row,
    ``microstep_preserves,
    ``joint_transition_row_sum,
    ``regular_block_probability,
    ``stationary_projection,
    ``crisis_mass,
    ``fermi_complement,
    ``fermi_range,
    ``signing_identity,
    ``conditional_complement,
    ``saturation_error,
    ``conditional_flux,
    ``conditional_rates,
    ``regular_redraw_cap,
    ``crisis_redraw_cap,
    ``uniform_relief_bounds,
    ``baseline_saturation_error,
    ``positive_cut_lowers_welfare,
    ``duration_mass,
    ``duration_rates,
    ``crisis_carryover,
    ``duration_constants,
    ``budget_split,
    ``spending_growth,
    ``cash_ceiling,
    ``equal_budget_difference,
    ``value_break_even,
    ``additional_tonnes,
    ``reference_redraw_tail,
    ``delivery_redraw_bound,
    ``delivery_share_bound,
    ``delivery_below_zero,
    ``carryover_value,
    ``delivery_service_cap]
  let mut used : NameSet := {}
  for name in results do
    for axiomName in ← collectAxioms name do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains axiomName do
        throwError "Unexpected axiom in {name}: {axiomName}"
      used := used.insert axiomName
  logInfo m!"Checked {results.length} theorems. Axioms used: {used.toList}"
