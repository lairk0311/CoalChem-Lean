import Mathlib.Data.Real.Basic

namespace CoalChem

structure ModelParams where
  nProjects : ℝ
  qEmergency : ℝ
  demandGap : ℝ
  callProbability : ℝ
  kappa : ℝ
  hN : 0 < nProjects
  hQ : 0 < qEmergency
  hD : 0 < demandGap
  hp0 : 0 ≤ callProbability
  hp1 : callProbability ≤ 1
  hk : 0 < kappa

end CoalChem
