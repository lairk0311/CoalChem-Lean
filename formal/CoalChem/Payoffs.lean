import CoalChem.Parameters

namespace CoalChem

inductive Policy where
  | S0
  | S1
  | S2
  | S12
  deriving DecidableEq, Repr

def capacityRate (a : ℝ) (policy : Policy) : ℝ :=
  match policy with
  | Policy.S0 => 0
  | Policy.S1 => a
  | Policy.S2 => 0
  | Policy.S12 => a

def outputSubsidy (s : ℝ) (policy : Policy) : ℝ :=
  match policy with
  | Policy.S0 => 0
  | Policy.S1 => 0
  | Policy.S2 => s
  | Policy.S12 => s

/-- Payoff to a rare potential entrant is qEmergency; aggregate supply at x=0 is zero. -/
noncomputable def callPerProject (p : ModelParams) (x : ℝ) : ℝ :=
  if x ≤ 0 then p.qEmergency
  else min p.qEmergency (p.demandGap / (p.nProjects * x))

noncomputable def payoffGap
    (p : ModelParams) (policy : Policy)
    (baseMargin a s reliableDailyCapacity emergencyMargin x : ℝ) : ℝ :=
  baseMargin
    + capacityRate a policy * reliableDailyCapacity
    + p.callProbability * callPerProject p x
        * (emergencyMargin + outputSubsidy s policy)

end CoalChem
