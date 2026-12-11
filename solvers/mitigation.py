"""Error mitigation: readout-error inversion and zero-noise extrapolation."""
import numpy as np

from solvers.noise_model import confusion_matrix, apply_per_qubit
from solvers.qaoa_density import measured_probs


def readout_unmix(probs: np.ndarray, r01: float, r10: float, n: int) -> np.ndarray:
    """Apply M^-1 on every qubit (tensor-wise). May contain small negatives."""
    return apply_per_qubit(probs, np.linalg.inv(confusion_matrix(r01, r10)), n)


def readout_mitigate(probs: np.ndarray, r01: float, r10: float, n: int) -> np.ndarray:
    """Readout inversion, then clip negatives and renormalize."""
    q = np.clip(readout_unmix(probs, r01, r10, n), 0, None)
    return q / q.sum()


def zne_extrapolate(factors: list[int], values: list[float], method: str) -> tuple[list[float], float]:
    """Fit <C>(s) and evaluate at s=0. Returns (fit coefficients, highest power first; value).

    exponential fits log<C> linearly in s, so the value is exp(fit(0)).
    """
    s = np.asarray(factors, dtype=float)
    v = np.asarray(values, dtype=float)
    if method == "exponential":
        coeffs = np.polyfit(s, np.log(np.maximum(v, 1e-12)), 1)
        return coeffs.tolist(), float(np.exp(np.polyval(coeffs, 0.0)))
    deg = 1 if method == "linear" else len(s) - 1
    coeffs = np.polyfit(s, v, deg)
    return coeffs.tolist(), float(np.polyval(coeffs, 0.0))


def run_zne(params, p, n, edges, costs, p1, p2, r01, r10, factors, method, readout_fix=False, deadline=None) -> dict:
    """Evaluate <C> at each folding scale (optionally readout-mitigating each run), then extrapolate."""
    values = []
    for s in factors:
        if deadline is not None:
            deadline.check()
        probs = measured_probs(params, p, n, edges, p1, p2, r01, r10, scale=s)
        if readout_fix:
            probs = readout_mitigate(probs, r01, r10, n)
        values.append(float(probs @ costs))
    fit, value = zne_extrapolate(factors, values, method)
    return dict(factors=list(factors), values=values, method=method, fit=fit, extrapolated=value)
