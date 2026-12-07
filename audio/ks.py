"""Plucked-string synthesis (Karplus-Strong), as a pure function so fixture_music can run it in a
worker PROCESS: computed in the main process it took 16-24 ms of Python holding the GIL per pluck,
which stalled the audio callback (10.7 ms blocks) and clicked."""
import numpy as np


def render(f, amp, dur, sr, seed=None):
    rng = np.random.default_rng(seed)
    P = max(int(round(sr / f)), 2)
    T = dur + 0.6
    N = int(T * sr) + P
    bright = float(np.clip(0.35 + 0.6 * amp, 0.2, 0.95))
    exc = rng.uniform(-1, 1, P)
    for _ in range(int((1 - bright) * 6) + 1):              # softer pluck: duller excitation
        exc = 0.5 * (exc + np.roll(exc, 1))
    exc -= exc.mean()
    d = 10 ** (-3.0 / (f * max(dur, 0.5) * 1.3))           # loop gain for a T60 of ~1.3 x dur
    y = np.zeros(N + 1); y[1:P + 1] = exc                    # y[0] is a pad for the n-P-1 tap
    k = P + 1
    while k < N + 1:
        m = min(P, N + 1 - k)
        y[k:k + m] = d * 0.5 * (y[k - P:k - P + m] + y[k - P - 1:k - P - 1 + m])
        k += m
    y = y[1:]
    t = np.arange(N) / sr
    y = y / (np.abs(exc).max() + 1e-9) + 0.5 * np.sin(2 * np.pi * f * t) * np.exp(-t / max(dur * 0.6, 0.3))
    y *= np.minimum(t / 0.002, 1.0) * np.clip((T - t) / 0.3, 0.0, 1.0)
    return (np.tanh(y * 1.2) * amp * 0.9).astype(np.float64)
