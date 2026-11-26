"""Signed IF error encoder for the early spiking experiments."""
import numpy as np

from if_neuron import IFNeuron


class SignedErrorIF:
    """Two nonnegative IF populations encode positive/negative PC errors.

    Each population integrates a rectified input. Partial charge is retained
    when the sign changes. The two channels are a chosen encoding, not a
    claim that this is the only possible spiking predictive-coding model.
    """
    def __init__(self, shape, threshold=0.05):
        self.positive = IFNeuron(shape, threshold)
        self.negative = IFNeuron(shape, threshold)
        self.threshold = float(threshold)

    def reset(self):
        self.positive.reset()
        self.negative.reset()

    def step(self, error, dt):
        error = np.asarray(error, dtype=np.float64)
        if not np.isfinite(error).all():
            raise ValueError("error must be finite")
        positive_spikes = self.positive.step(np.maximum(error, 0.0), dt)
        negative_spikes = self.negative.step(np.maximum(-error, 0.0), dt)
        return positive_spikes, negative_spikes

    def decode(self, positive_spikes, negative_spikes, dt):
        """Instantaneous pulse amplitude, NOT a smooth error estimate."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        signed_spikes = (np.asarray(positive_spikes, dtype=np.float64)
                         - np.asarray(negative_spikes, dtype=np.float64))
        return self.threshold / dt * signed_spikes
