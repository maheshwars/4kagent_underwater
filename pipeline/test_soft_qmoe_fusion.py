"""
Test and validation script for Soft Q-MoE Fusion module.

This script provides standalone tests for each component of the soft fusion system
without requiring the full 4KAgent pipeline. Useful for development and debugging.

Run with: python test_soft_qmoe_fusion.py
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_tool_feature_builder():
    """Test the ToolFeatureBuilder module."""
    logger.info("=" * 60)
    logger.info("Testing ToolFeatureBuilder")
    logger.info("=" * 60)
    
    from soft_qmoe_fusion import ToolFeatureBuilder
    
    batch_size = 2
    num_tools = 8
    num_tasks = 8
    num_stages = 3
    
    # Initialize module
    builder = ToolFeatureBuilder(
        num_tools=num_tools,
        num_tasks=num_tasks,
        num_stages=num_stages,
    )
    
    logger.info(f"ToolFeatureBuilder initialized.")
    logger.info(f"  Output dimension: {builder.output_dim}")
    
    # Create dummy inputs
    raw_quality = torch.randn(batch_size, num_tools, 5)
    tool_ids = torch.randint(0, num_tools, (batch_size, num_tools))
    task_ids = torch.randint(0, num_tasks, (batch_size,))
    stage_ids = torch.randint(0, num_stages, (batch_size,))
    memory_features = torch.randn(batch_size, num_tools, 3)
    
    logger.info(f"Input shapes:")
    logger.info(f"  raw_quality: {raw_quality.shape}")
    logger.info(f"  tool_ids: {tool_ids.shape}")
    logger.info(f"  task_ids: {task_ids.shape}")
    logger.info(f"  stage_ids: {stage_ids.shape}")
    logger.info(f"  memory_features: {memory_features.shape}")
    
    # Forward pass
    output = builder(
        raw_quality=raw_quality,
        tool_ids=tool_ids,
        task_ids=task_ids,
        stage_ids=stage_ids,
        memory_features=memory_features,
    )
    
    logger.info(f"Output shape: {output.shape}")
    assert output.shape == (batch_size, num_tools, builder.output_dim), \
        f"Expected shape {(batch_size, num_tools, builder.output_dim)}, got {output.shape}"
    
    logger.info("✓ ToolFeatureBuilder test PASSED\n")
    return True


def test_qweight_net():
    """Test the QWeightNet module."""
    logger.info("=" * 60)
    logger.info("Testing QWeightNet")
    logger.info("=" * 60)
    
    from soft_qmoe_fusion import QWeightNet
    
    batch_size = 2
    num_tools = 8
    feature_dim = 40
    
    # Initialize module
    net = QWeightNet(feature_dim=feature_dim, hidden_dim=32)
    
    logger.info(f"QWeightNet initialized with feature_dim={feature_dim}")
    
    # Create dummy input
    tool_features = torch.randn(batch_size, num_tools, feature_dim)
    
    logger.info(f"Input shape: {tool_features.shape}")
    
    # Forward pass
    weights, uncertainty = net(tool_features)
    
    logger.info(f"Output shapes:")
    logger.info(f"  weights: {weights.shape}")
    logger.info(f"  uncertainty: {uncertainty.shape}")
    
    # Validate shapes
    assert weights.shape == (batch_size, num_tools, 1, 1, 1), \
        f"Expected weights shape {(batch_size, num_tools, 1, 1, 1)}, got {weights.shape}"
    assert uncertainty.shape == (batch_size, num_tools), \
        f"Expected uncertainty shape {(batch_size, num_tools)}, got {uncertainty.shape}"
    
    # Validate properties
    weights_2d = weights.squeeze()
    weight_sum = weights_2d.sum(dim=1)
    logger.info(f"Weight sums (per batch): {weight_sum.detach().numpy()}")
    assert torch.allclose(weight_sum, torch.ones(batch_size), atol=1e-5), \
        "Weights should sum to 1 across tools"
    
    assert (uncertainty > 0).all(), "Uncertainty should be strictly positive"
    
    logger.info(f"Sample weights: {weights_2d[0].detach().numpy()}")
    logger.info(f"Sample uncertainty: {uncertainty[0].detach().numpy()}")
    
    logger.info("✓ QWeightNet test PASSED\n")
    return True


def test_feature_fusion_net():
    """Test the FeatureFusionNet module."""
    logger.info("=" * 60)
    logger.info("Testing FeatureFusionNet")
    logger.info("=" * 60)
    
    from soft_qmoe_fusion import FeatureFusionNet
    
    batch_size = 1
    num_tools = 4
    height, width = 256, 256
    
    # Initialize module
    net = FeatureFusionNet(in_channels=3, feature_channels=16)
    
    logger.info(f"FeatureFusionNet initialized")
    
    # Create dummy inputs
    images = torch.rand(batch_size, num_tools, 3, height, width)
    
    # Create dummy weights (sum to 1 per batch)
    weights = torch.ones(batch_size, num_tools, 1, 1, 1) / num_tools
    
    logger.info(f"Input shapes:")
    logger.info(f"  images: {images.shape}")
    logger.info(f"  weights: {weights.shape}")
    
    # Forward pass
    fused_image = net(images, weights)
    
    logger.info(f"Output shape: {fused_image.shape}")
    assert fused_image.shape == (batch_size, 3, height, width), \
        f"Expected shape {(batch_size, 3, height, width)}, got {fused_image.shape}"
    
    # Check output is in valid range
    assert fused_image.min() >= 0.0 and fused_image.max() <= 1.0, \
        "Output should be in [0, 1] range"
    
    logger.info(f"Output value range: [{fused_image.min():.4f}, {fused_image.max():.4f}]")
    
    logger.info("✓ FeatureFusionNet test PASSED\n")
    return True


def test_soft_qmoe_fusion():
    """Test the complete SoftQMoEFusion module."""
    logger.info("=" * 60)
    logger.info("Testing SoftQMoEFusion (complete pipeline)")
    logger.info("=" * 60)
    
    from soft_qmoe_fusion import SoftQMoEFusion
    
    batch_size = 1
    num_tools = 4
    height, width = 256, 256
    feature_dim = 40
    
    # Initialize module
    fusion = SoftQMoEFusion(
        feature_dim=feature_dim,
        weight_net_hidden_dim=32,
        fusion_feature_channels=16,
    )
    
    logger.info(f"SoftQMoEFusion initialized")
    
    # Create dummy inputs
    images = torch.rand(batch_size, num_tools, 3, height, width)
    tool_features = torch.randn(batch_size, num_tools, feature_dim)
    
    logger.info(f"Input shapes:")
    logger.info(f"  images: {images.shape}")
    logger.info(f"  tool_features: {tool_features.shape}")
    
    # Forward pass
    fused_image, weights, uncertainty = fusion(images, tool_features)
    
    logger.info(f"Output shapes:")
    logger.info(f"  fused_image: {fused_image.shape}")
    logger.info(f"  weights: {weights.shape}")
    logger.info(f"  uncertainty: {uncertainty.shape}")
    
    assert fused_image.shape == (batch_size, 3, height, width)
    assert weights.shape == (batch_size, num_tools, 1, 1, 1)
    assert uncertainty.shape == (batch_size, num_tools)
    
    logger.info(f"Sample weights: {weights[0, :, 0, 0, 0].detach().numpy()}")
    logger.info(f"Sample uncertainty: {uncertainty[0].detach().numpy()}")
    
    logger.info("✓ SoftQMoEFusion test PASSED\n")
    return True


def test_soft_moe_fusion_pipeline():
    """Test the high-level SoftMoEFusionPipeline."""
    logger.info("=" * 60)
    logger.info("Testing SoftMoEFusionPipeline (high-level interface)")
    logger.info("=" * 60)
    
    from soft_qmoe_fusion import SoftMoEFusionPipeline
    
    num_tools = 4
    height, width = 256, 256
    
    # Initialize pipeline
    pipeline = SoftMoEFusionPipeline(
        num_tools=num_tools,
        num_tasks=8,
        num_stages=3,
        use_soft_fusion=True,
        device="cpu",
        logger_obj=logger,
    )
    
    logger.info(f"SoftMoEFusionPipeline initialized with soft_fusion enabled")
    
    # Create dummy inputs
    candidate_images = torch.rand(num_tools, 3, height, width)
    quality_scores = [0.7, 0.8, 0.6, 0.75]
    tool_ids = torch.arange(num_tools)
    
    logger.info(f"Input shapes:")
    logger.info(f"  candidate_images: {candidate_images.shape}")
    logger.info(f"  quality_scores: {quality_scores}")
    logger.info(f"  tool_ids: {tool_ids.shape}")
    
    # Forward pass
    fused_image, weights = pipeline(
        candidate_images=candidate_images,
        quality_scores=quality_scores,
        tool_ids=tool_ids,
        task_id=0,
        stage_id=0,
    )
    
    logger.info(f"Output shapes:")
    logger.info(f"  fused_image: {fused_image.shape}")
    logger.info(f"  weights: {weights.shape if weights is not None else 'None'}")
    
    assert fused_image.shape == (1, 3, height, width)
    
    logger.info("✓ SoftMoEFusionPipeline (soft fusion) test PASSED")
    
    # Test hard selection mode
    logger.info("\nTesting SoftMoEFusionPipeline in hard selection mode...")
    pipeline.use_soft_fusion = False
    
    fused_image, weights = pipeline(
        candidate_images=candidate_images,
        quality_scores=quality_scores,
        tool_ids=tool_ids,
        task_id=0,
        stage_id=0,
    )
    
    logger.info(f"Hard selection output:")
    logger.info(f"  fused_image: {fused_image.shape}")
    logger.info(f"  weights: {weights}")
    
    assert weights is None, "Hard selection should return None for weights"
    
    logger.info("✓ SoftMoEFusionPipeline (hard selection) test PASSED\n")
    return True


def test_integration_example():
    """Test a realistic integration scenario."""
    logger.info("=" * 60)
    logger.info("Testing Realistic Integration Scenario")
    logger.info("=" * 60)
    
    from soft_qmoe_fusion import (
        ToolFeatureBuilder,
        SoftQMoEFusion,
    )
    
    # Simulate a real workflow
    batch_size = 1
    num_tools = 8
    num_tasks = 8
    num_stages = 3
    height, width = 512, 512
    
    logger.info("Simulating image restoration workflow...")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Number of tools: {num_tools}")
    logger.info(f"  Image resolution: {height}x{width}")
    
    # Stage 1: Build features
    feature_builder = ToolFeatureBuilder(
        num_tools=num_tools,
        num_tasks=num_tasks,
        num_stages=num_stages,
    )
    
    raw_quality = torch.randn(batch_size, num_tools, 5)
    tool_ids = torch.randint(0, num_tools, (batch_size, num_tools))
    task_ids = torch.full((batch_size,), 3, dtype=torch.long)  # denoising task
    stage_ids = torch.full((batch_size,), 1, dtype=torch.long)  # mid stage
    memory_features = torch.zeros(batch_size, num_tools, 3)
    
    tool_features = feature_builder(
        raw_quality=raw_quality,
        tool_ids=tool_ids,
        task_ids=task_ids,
        stage_ids=stage_ids,
        memory_features=memory_features,
    )
    
    logger.info(f"✓ Features built: {tool_features.shape}")
    
    # Stage 2: Load images and fuse
    images = torch.rand(batch_size, num_tools, 3, height, width)
    
    fusion = SoftQMoEFusion(feature_dim=40)
    fused_image, weights, uncertainty = fusion(images, tool_features)
    
    logger.info(f"✓ Images fused: {fused_image.shape}")
    logger.info(f"  Average weight: {weights.mean():.4f}")
    logger.info(f"  Max weight: {weights.max():.4f}")
    logger.info(f"  Min weight: {weights.min():.4f}")
    logger.info(f"  Average uncertainty: {uncertainty.mean():.4f}")
    
    # Verify properties
    assert fused_image.shape == (batch_size, 3, height, width)
    assert torch.allclose(weights.sum(dim=1), torch.ones(batch_size, 1, 1, 1), atol=1e-5)
    assert (uncertainty > 0).all()
    
    logger.info("✓ Integration test PASSED\n")
    return True


def main():
    """Run all tests."""
    logger.info("\n" + "=" * 60)
    logger.info("SOFT Q-MOE FUSION MODULE TEST SUITE")
    logger.info("=" * 60 + "\n")
    
    tests = [
        ("ToolFeatureBuilder", test_tool_feature_builder),
        ("QWeightNet", test_qweight_net),
        ("FeatureFusionNet", test_feature_fusion_net),
        ("SoftQMoEFusion", test_soft_qmoe_fusion),
        ("SoftMoEFusionPipeline", test_soft_moe_fusion_pipeline),
        ("Integration Scenario", test_integration_example),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            logger.error(f"✗ {test_name} test FAILED: {e}")
            import traceback
            traceback.print_exc()
            results[test_name] = False
    
    # Summary
    logger.info("=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        logger.info(f"{test_name}: {status}")
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("\n🎉 All tests passed! The soft fusion module is ready to use.")
        return 0
    else:
        logger.error(f"\n❌ {total - passed} test(s) failed. Please fix before integration.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
