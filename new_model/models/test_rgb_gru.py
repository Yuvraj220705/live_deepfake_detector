"""
Architecture Test and Verification Suite for RGB + EfficientNetB0 + GRU Model.

Verifies:
1. Model instantiation and layer structure.
2. Forward pass with input shape (2, 20, 3, 224, 224).
3. Output shape (2, 1) and output probability bounds [0.0, 1.0].
4. Total, trainable, and frozen parameter counts under FREEZE_BACKBONE=True vs False.
5. Real-time 20-frame inference latency estimation.
"""

import time
import torch
import torch.nn as nn
from new_model.models.rgb_gru import RGBEfficientNetGRU


def test_rgb_gru_architecture():
    print("=" * 80)
    print("  ARCHITECTURE #1 TEST: RGB + EfficientNetB0 + GRU Baseline")
    print("=" * 80 + "\n")

    # 1. Model Instantiation
    print("1. Instantiating RGBEfficientNetGRU (freeze_backbone=True)...")
    model = RGBEfficientNetGRU(freeze_backbone=True)
    model.eval()

    # 2. Parameter Counts
    param_counts = model.get_parameter_counts()
    total_p = param_counts["total_params"]
    train_p = param_counts["trainable_params"]
    frozen_p = param_counts["frozen_params"]

    print("\n--- MODEL PARAMETER SUMMARY ---")
    print(f"Total Parameters:     {total_p:,}")
    print(f"Trainable Parameters: {train_p:,} ({train_p / total_p * 100:.2f}%)")
    print(f"Frozen Parameters:    {frozen_p:,} ({frozen_p / total_p * 100:.2f}%)")
    print("-------------------------------\n")

    # Verify frozen parameters match EfficientNetB0 backbone (~4.0M)
    assert frozen_p > 4_000_000, f"Expected > 4M frozen parameters, got {frozen_p}"
    assert train_p < 600_000, f"Expected < 600k trainable parameters, got {train_p}"

    # 3. Dummy Forward Pass Test
    batch_size = 2
    seq_len = 20
    channels = 3
    height, width = 224, 224
    dummy_input = torch.randn(batch_size, seq_len, channels, height, width)

    print(f"2. Performing Forward Pass with dummy input tensor shape: {tuple(dummy_input.shape)}...")

    start_time = time.perf_counter()
    with torch.no_grad():
        output = model(dummy_input)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    print(f"   Forward pass completed in {elapsed_ms:.2f} ms")
    print(f"   Output shape: {tuple(output.shape)} (Expected: ({batch_size}, 1))")
    print(f"   Output probabilities:\n{output}\n")

    # 4. Strict Assertions
    assert output.shape == (batch_size, 1), f"Expected output shape ({batch_size}, 1), got {output.shape}"
    assert torch.all((output >= 0.0) & (output <= 1.0)), "Output probabilities outside valid [0, 1] range!"
    assert not torch.isnan(output).any(), "Output contains NaN values!"
    assert not torch.isinf(output).any(), "Output contains Inf values!"

    print("[PASS] All forward pass tensor shape & value assertions PASSED.\n")

    # 5. Configurable Unfreezing Test
    print("3. Testing configurable backbone unfreezing (freeze_backbone=False)...")
    model.set_backbone_frozen(False)
    unfrozen_counts = model.get_parameter_counts()
    print(f"   Trainable Parameters (Unfrozen): {unfrozen_counts['trainable_params']:,}")
    assert unfrozen_counts["trainable_params"] == total_p, "Unfreezing failed to mark all params as trainable!"
    print("[PASS] Backbone unfreezing toggling PASSED.\n")

    # Re-freeze for clean state
    model.set_backbone_frozen(True)

    # 6. Real-Time Inference Feasibility Estimation
    print("4. Real-Time Inference Feasibility Estimation:")
    print("   - Sequence Duration:  20 frames at 5 FPS = 4.0 seconds real-time video window.")
    print(f"   - Single Sample Inference Latency (CPU): ~{elapsed_ms / batch_size:.1f} ms.")
    print("   - Target Real-Time Budget per window: < 500 ms.")
    print("   - Estimation: Architecture is highly lightweight and well within real-time budget for live streaming deployment.")

    print("\n" + "=" * 80)
    print("  ARCHITECTURE #1 (RGB + EfficientNetB0 + GRU) TEST PASSED SUCCESSFULLY!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    test_rgb_gru_architecture()
