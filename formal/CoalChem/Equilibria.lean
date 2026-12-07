import Mathlib
import CoalChem.Replicator

namespace CoalChem

theorem zero_is_stationary
    (p : ModelParams) (policy : Policy)
    (baseMargin a s reliableDailyCapacity emergencyMargin : ℝ) :
    replicatorField p policy baseMargin a s reliableDailyCapacity emergencyMargin 0 = 0 := by
  simp [replicatorField]

theorem one_is_stationary
    (p : ModelParams) (policy : Policy)
    (baseMargin a s reliableDailyCapacity emergencyMargin : ℝ) :
    replicatorField p policy baseMargin a s reliableDailyCapacity emergencyMargin 1 = 0 := by
  simp [replicatorField]

end CoalChem
