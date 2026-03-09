"""
Example Training Script for Soft Q-MoE Fusion Module

This script demonstrates how to train the Soft Q-MoE fusion module using the
unsupervised framework. It can work with:
1. Synthetic data (for quick testing)
2. Real 4KAgent output directories
3. Mixed supervised + unsupervised data

Usage:
    python train_soft_qmoe.py --mode synthetic --epochs 50 --batch_size 8
    python train_soft_qmoe.py --mode real --output_dir ./4k_outputs --epochs 100
"""

import torch
import argparse
import logging
from pathlib import Path
from datetime import datetime
import yaml

from soft_qmoe_fusion import (
    ToolFeatureBuilder,
    SoftQMoEFusion,
)
from soft_qmoe_training import (
    UnsupervisedQMoELoss,
    SemiSupervisedQMoELoss,
    QMoETrainer,
)
from soft_qmoe_training_data import (
    SyntheticQMoEDataset,
    QMoETrainingDataset,
    create_data_loaders,
)


# Setup logging
def setup_logging(log_dir: Path):
    """Setup logging to file and console."""
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ]
    )
    
    return logging.getLogger(__name__)


def create_config(args) -> dict:
    """Create training configuration from arguments."""
    config = {
        "mode": args.mode,
        "device": args.device,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "early_stopping_patience": args.patience,
        
        # Model architecture
        "model": {
            "feature_dim": 40,
            "weight_net_hidden_dim": 32,
            "fusion_feature_channels": 16,
        },
        
        # Feature builder
        "feature_builder": {
            "num_tools": args.num_tools,
            "num_tasks": args.num_tasks,
            "num_stages": args.num_stages,
        },
        
        # Loss weights (unsupervised)
        "loss_unsupervised": {
            "weight_quality": 1.0,
            "weight_entropy": 0.1,
            "weight_uncertainty": 0.05,
            "weight_diversity": 0.1,
        },
        
        # Loss weights (semi-supervised, if using GT)
        "loss_semi_supervised": {
            "weight_quality": 1.0,
            "weight_lpips": 0.5,
            "weight_entropy": 0.1,
            "weight_uncertainty": 0.05,
        },
    }
    return config


def train_unsupervised(args, logger):
    """Train using unsupervised learning."""
    logger.info("=" * 70)
    logger.info("STARTING UNSUPERVISED TRAINING")
    logger.info("=" * 70)
    
    device = args.device
    config = create_config(args)
    
    # Create dataset
    logger.info(f"Creating {args.mode} dataset...")
    if args.mode == "synthetic":
        dataset = SyntheticQMoEDataset(
            num_samples=args.num_samples,
            num_tools=args.num_tools,
            num_tasks=args.num_tasks,
            num_stages=args.num_stages,
            image_size=(args.image_size, args.image_size),
            logger_obj=logger,
        )
    else:  # real
        dataset = QMoETrainingDataset(
            output_dir=Path(args.output_dir),
            num_tools=args.num_tools,
            image_size=(args.image_size, args.image_size),
            logger_obj=logger,
        )
    
    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, eval_loader = create_data_loaders(
        dataset,
        batch_size=args.batch_size,
        train_split=0.8,
        num_workers=args.num_workers,
    )
    
    logger.info(f"Train samples: {len(train_loader) * args.batch_size}")
    logger.info(f"Eval samples: {len(eval_loader) * args.batch_size}")
    
    # Create models
    logger.info("Creating models...")
    feature_builder = ToolFeatureBuilder(
        num_tools=args.num_tools,
        num_tasks=args.num_tasks,
        num_stages=args.num_stages,
    )
    
    soft_moe_fusion = SoftQMoEFusion(
        feature_dim=config["model"]["feature_dim"],
        weight_net_hidden_dim=config["model"]["weight_net_hidden_dim"],
        fusion_feature_channels=config["model"]["fusion_feature_channels"],
    )
    
    # Create loss function
    loss_fn = UnsupervisedQMoELoss(
        weight_quality=config["loss_unsupervised"]["weight_quality"],
        weight_entropy=config["loss_unsupervised"]["weight_entropy"],
        weight_uncertainty=config["loss_unsupervised"]["weight_uncertainty"],
        weight_diversity=config["loss_unsupervised"]["weight_diversity"],
    )
    
    # Create optimizer
    params = list(soft_moe_fusion.parameters()) + list(feature_builder.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = QMoETrainer(
        model=soft_moe_fusion,
        feature_builder=feature_builder,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        logger_obj=logger,
        checkpoint_dir=Path(args.checkpoint_dir),
    )
    
    # Log configuration
    logger.info("Configuration:")
    for key, value in config.items():
        if isinstance(value, dict):
            logger.info(f"  {key}:")
            for k, v in value.items():
                logger.info(f"    {k}: {v}")
        else:
            logger.info(f"  {key}: {value}")
    
    # Train
    logger.info("\nStarting training loop...")
    trainer.train_epoch(
        train_loader=train_loader,
        eval_loader=eval_loader,
        max_epochs=args.epochs,
        early_stopping_patience=args.patience,
    )
    
    # Save final logs
    trainer.save_training_log()
    
    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Best checkpoint saved to: {args.checkpoint_dir}/best.pt")
    logger.info(f"Training logs saved to: {args.checkpoint_dir}/training_log.json")
    
    return trainer


def main():
    parser = argparse.ArgumentParser(
        description="Train Soft Q-MoE Fusion Module",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Mode and data
    parser.add_argument(
        "--mode",
        choices=["synthetic", "real"],
        default="synthetic",
        help="Training data mode: synthetic or real 4KAgent outputs",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./4k_agent_outputs",
        help="Directory with 4KAgent outputs (when mode=real)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of synthetic samples (when mode=synthetic)",
    )
    
    # Training hyperparameters
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for training",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
        help="Weight decay for optimizer",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience",
    )
    
    # Model architecture
    parser.add_argument(
        "--num_tools",
        type=int,
        default=8,
        help="Number of tools in fusion",
    )
    parser.add_argument(
        "--num_tasks",
        type=int,
        default=8,
        help="Number of restoration tasks",
    )
    parser.add_argument(
        "--num_stages",
        type=int,
        default=3,
        help="Number of execution stages",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=256,
        help="Image size (assumed square)",
    )
    
    # System
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on (cuda or cpu)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./soft_qmoe_checkpoints",
        help="Directory to save checkpoints",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_dir = Path(args.checkpoint_dir) / "logs"
    logger = setup_logging(log_dir)
    
    logger.info("Soft Q-MoE Fusion Module - Training Script")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    logger.info(f"Device: {args.device}")
    
    # Train
    try:
        trainer = train_unsupervised(args, logger)
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

# ============================================================================
# EXAMPLE TRAINING COMMANDS
# ============================================================================

"""
# 1. Quick test with synthetic data (small scale)
python train_soft_qmoe.py \
    --mode synthetic \
    --num_samples 50 \
    --batch_size 4 \
    --epochs 10 \
    --image_size 256 \
    --checkpoint_dir ./checkpoints_test

# 2. Full unsupervised training with synthetic data
python train_soft_qmoe.py \
    --mode synthetic \
    --num_samples 500 \
    --batch_size 8 \
    --epochs 100 \
    --lr 1e-4 \
    --patience 15 \
    --image_size 512 \
    --checkpoint_dir ./checkpoints_unsupervised

# 3. Training with real 4KAgent outputs
python train_soft_qmoe.py \
    --mode real \
    --output_dir ./4k_agent_outputs \
    --batch_size 8 \
    --epochs 100 \
    --num_tools 8 \
    --checkpoint_dir ./checkpoints_real

# 4. High-resolution training (larger models)
python train_soft_qmoe.py \
    --mode synthetic \
    --num_samples 1000 \
    --batch_size 4 \
    --epochs 200 \
    --image_size 1024 \
    --lr 5e-5 \
    --checkpoint_dir ./checkpoints_hires
"""
