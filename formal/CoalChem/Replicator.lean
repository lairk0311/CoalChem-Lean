import Mathlib
import CoalChem.Payoffs

namespace CoalChem

def replicatorField
    (p : ModelParams) (policy : Policy)
    (baseMargin a s reliableDailyCapacity emergencyMargin x : ℝ) : ℝ :=
  p.kappa * x * (1 - x)
    * payoffGap p policy baseMargin a s reliableDailyCapacity emergencyMargin x

end CoalChem
