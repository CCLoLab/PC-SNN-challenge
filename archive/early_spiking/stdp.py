"""Pair-based STDP eligibility, without ReLU or activation derivatives.

Pre/post traces are neuron-local; eligibility is synapse-local (batch, pre,
post). Positive timing increments potentiate; negative increments depress.
Optional modulation produces a three-factor rule, not BP or guaranteed PC.
"""
import numpy as np


class PairSTDP:
    def __init__(self, batch_size, pre_units, post_units, dt=0.001,
                 tau_pre=0.02, tau_post=0.02, tau_eligibility=0.1,
                 a_plus=1.0, a_minus=1.0):
        if any(not isinstance(n, (int, np.integer)) or n < 1
               for n in (batch_size, pre_units, post_units)):
            raise ValueError("population sizes must be positive integers")
        if any(not np.isfinite(v) or v <= 0
               for v in (dt, tau_pre, tau_post, tau_eligibility)):
            raise ValueError("dt and time constants must be positive")
        if any(not np.isfinite(v) or v < 0 for v in (a_plus, a_minus)):
            raise ValueError("STDP amplitudes must be finite and nonnegative")
        self.pre_decay = np.exp(-dt / tau_pre)
        self.post_decay = np.exp(-dt / tau_post)
        self.eligibility_decay = np.exp(-dt / tau_eligibility)
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.pre_trace = np.zeros((batch_size, pre_units))
        self.post_trace = np.zeros((batch_size, post_units))
        self.eligibility = np.zeros((batch_size, pre_units, post_units))

    def reset(self):
        self.pre_trace.fill(0)
        self.post_trace.fill(0)
        self.eligibility.fill(0)

    def step(self, pre_spikes, post_spikes):
        pre = np.asarray(pre_spikes, dtype=np.float64)
        post = np.asarray(post_spikes, dtype=np.float64)
        if pre.shape != self.pre_trace.shape or post.shape != self.post_trace.shape:
            raise ValueError("spike shapes must match the populations")
        if not np.all((pre == 0) | (pre == 1)) or not np.all((post == 0) | (post == 1)):
            raise ValueError("spikes must be binary events")
        self.pre_trace *= self.pre_decay
        self.post_trace *= self.post_decay
        # Use PAST traces. Same-bin pre/post events do not pair with each other.
        ltp = self.a_plus * self.pre_trace[:, :, None] * post[:, None, :]
        ltd = self.a_minus * pre[:, :, None] * self.post_trace[:, None, :]
        increment = ltp - ltd
        self.eligibility *= self.eligibility_decay
        self.eligibility += increment
        self.pre_trace += pre
        self.post_trace += post
        return increment

    def modulated_update(self, modulator, learning_rate=1.0):
        """Return a proposed weight increment; this does not modify weights.

        modulator shape is (batch, post_units). It is broadcast across all
        incoming synapses. Caller defines when to apply this sampled update;
        repeated time integration requires its own dt/learning-rate convention.
        """
        modulator = np.asarray(modulator, dtype=np.float64)
        if modulator.shape != self.post_trace.shape or not np.isfinite(modulator).all():
            raise ValueError("modulator must have shape (batch, post_units) and be finite")
        if not np.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("learning rate must be finite and nonnegative")
        return learning_rate * np.mean(self.eligibility * modulator[:, None, :], axis=0)
