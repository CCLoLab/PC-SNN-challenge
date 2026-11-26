"""Vectorized, non-leaky integrate-and-fire building blocks.

Discrete-time units: voltage += dt * current; one threshold crossing emits
one spike, then subtracts threshold (soft reset). At most one spike per step.
"""
import numpy as np


class IFNeuron:
    def __init__(self, shape, threshold=0.05):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        self.threshold = float(threshold)
        self.voltage = np.zeros(shape, dtype=np.float64)

    def reset(self):
        self.voltage.fill(0.0)

    def step(self, current, dt):
        current = np.asarray(current, dtype=np.float64)
        if current.shape != self.voltage.shape:
            raise ValueError("current shape must match the neuron population")
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(current).all():
            raise ValueError("dt must be positive and current must be finite")
        return self.step_charge(dt * current)

    def step_charge(self, charge):
        """Instantaneous voltage jump from a delta-current synapse.

        charge already includes synaptic weight and spike scale: no extra dt.
        """
        charge = np.asarray(charge, dtype=np.float64)
        if charge.shape != self.voltage.shape or not np.isfinite(charge).all():
            raise ValueError("charge must be finite and match the neuron population")
        self.voltage += charge
        spikes = self.voltage >= self.threshold
        self.voltage -= self.threshold * spikes
        return spikes
