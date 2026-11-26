"""Exponential low-pass trace of decoded signed error pulses.

This is a neuron-level filtered error signal, not a synaptic eligibility
trace. dt and tau use the same simulation-time units.
"""
import numpy as np


class ErrorTrace:
    def __init__(self, shape, dt, tau=0.1):
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(tau) or tau <= 0:
            raise ValueError("dt and tau must be finite and positive")
        self.alpha = -np.expm1(-dt / tau)
        self.value = np.zeros(shape, dtype=np.float64)

    def reset(self):
        self.value.fill(0.0)

    def step(self, pulse_error):
        pulse_error = np.asarray(pulse_error, dtype=np.float64)
        if pulse_error.shape != self.value.shape or not np.isfinite(pulse_error).all():
            raise ValueError("pulse error must be finite and match trace shape")
        # Equivalent to decay * trace + (1 - decay) * pulse_error.
        self.value += self.alpha * (pulse_error - self.value)
        return self.value
