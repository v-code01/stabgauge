"""The unstabilized sLSTM normalizer grows exponentially and overflows at an exact horizon;
the stabilizer converts that to linear, overflow-free growth.

With constant log-gates `a = logf > 0`, `b = logi`, the unstabilized normalizer is a
geometric sum,

    N_t = e^b (f^t - 1)/(f - 1) ,   f = e^a ,

growing exponentially, so it exceeds the largest finite double `exp(L)`, `L = ln(DBL_MAX)`,
at the exact horizon

    t* = floor( (L - b + ln(f - 1)) / a ) + 1 ,

carrying a `-b + ln(f - 1)` correction from the normalizer geometry. Under any overflow-safe
gauge both shifted gates are at most 1, so `N_t <= t` and `|C_t| <= t max|z|`: the stabilizer
turns exponential blow-up into at-most-linear growth, overflow-free for every realistic
length, while keeping the output bit-invariant (gauge.py).
"""
from __future__ import annotations

import math

L = math.log(1.7976931348623157e308)   # ln(DBL_MAX)


def overflow_horizon(a, b):
    """Exact step at which the unstabilized normalizer overflows a double: t*."""
    f = math.exp(a)
    return math.floor((L - b + math.log(f - 1)) / a) + 1


def naive_overflow_step(a, b, z=1.0, tmax=100000):
    """Simulate the unstabilized recurrence; return the step where N becomes non-finite."""
    C = N = 0.0
    f, i = math.exp(a), math.exp(b)
    for t in range(1, tmax + 1):
        N = f * N + i
        C = f * C + i * z
        if not math.isfinite(N):
            return t
    return None


def stabilized_bound(a, b, z=1.0, T=200000):
    """Run the max-stabilized recurrence to T; return (max N, max |C|) - linear-bounded."""
    C = N = 0.0
    m_prev = None
    maxN = maxC = 0.0
    for t in range(T):
        m = b if m_prev is None else max(b, a + m_prev)
        base = 0.0 if m_prev is None else m_prev
        fp, ip = math.exp(a + base - m), math.exp(b - m)
        N = fp * N + ip
        C = fp * C + ip * z
        maxN, maxC = max(maxN, N), max(maxC, abs(C))
        m_prev = m
    return maxN, maxC


if __name__ == "__main__":
    a, b = 0.5, 2.0
    print("the unstabilized normalizer overflows at the exact horizon:")
    print(f"  a={a}, b={b}: simulated overflow at t = {naive_overflow_step(a, b)},"
          f" formula t* = {overflow_horizon(a, b)}\n")

    maxN, maxC = stabilized_bound(a, b)
    print("the stabilized form grows at most linearly and never overflows:")
    print(f"  to t = 200000: max N = {maxN:.2f}, max |C| = {maxC:.2f}"
          f" (versus overflow at {naive_overflow_step(a, b)} unstabilized)")
