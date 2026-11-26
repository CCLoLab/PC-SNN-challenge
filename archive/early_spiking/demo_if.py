"""Inspect signed IF error encoding: uv run python demo_if.py."""
import numpy as np

from signed_error_if import SignedErrorIF


def main():
    # A small batch with three error units, positive/negative/zero.
    error = np.array([[1.0, -0.5, 0.0]])
    dt = 0.01
    steps = 200
    neurons = SignedErrorIF(error.shape, threshold=0.05)
    positive_count = np.zeros(error.shape, dtype=np.int64)
    negative_count = np.zeros(error.shape, dtype=np.int64)
    for _ in range(steps):
        positive_spikes, negative_spikes = neurons.step(error, dt)
        positive_count += positive_spikes
        negative_count += negative_spikes
    duration = steps * dt
    reconstructed = neurons.threshold * (positive_count - negative_count) / duration
    print("Input error:          ", error)
    print("Positive spike counts:", positive_count)
    print("Negative spike counts:", negative_count)
    print("Time-averaged decode: ", reconstructed)
    residual = neurons.positive.voltage - neurons.negative.voltage
    np.testing.assert_allclose(
        duration * error, duration * reconstructed + residual, atol=1e-12)
    print("Charge accounting passed: input integral = spike charge + residual.")
    print("This demonstrates error encoding, not PC inference or learning yet.")


if __name__ == "__main__":
    main()
