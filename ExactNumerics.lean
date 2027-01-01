import ExactNumerics.Policy.MonotonePolicyLattice
import ExactNumerics.DBM.BoxDichotomy
import ExactNumerics.DBM.GaloisRankTransfer
import ExactNumerics.DBM.NaryGaloisLattice
import ExactNumerics.DBM.Binary32MonotoneAbstractDomain
import ExactNumerics.DBM.Binary32OctagonGalois
import ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis
import ExactNumerics.DBM.UnaryMonotoneRankRelation
import ExactNumerics.DBM.ParityCapCover
import ExactNumerics.IEEE754.FixedFanFlipCore
import ExactNumerics.IEEE754.FloatCancellationFlipLaw
import ExactNumerics.IEEE754.BitExactStandardModel
import ExactNumerics.IEEE754.BitExactSummation
import ExactNumerics.IEEE754.ReductionTreeHardwareInvariance
import ExactNumerics.ChartStability.IdealVsNativeBinary32
import ExactNumerics.ChartStability.GaugeBreakingDecisionStability
import ExactNumerics.Software.CallEffects

/-!
# `ExactNumerics` (`v0.1.0`) — Bit-Exact IEEE-754 Verification, `ED10` Monotone Abstract
Domains, Reduction-Tree Sharpness, Gauge-Breaking Decision Stability & Call-Effect Bounds

Standalone Lean 4 package (`0 sorry`, 3 standard axioms `[Classical.choice, Quot.sound, propext]`)
layered strictly atop `mathlib@v4.32.1` and `verification-kernel@v0.1.0`.
-/
