"""
Training Framework for Soft Q-MoE Fusion Module

This module provides both unsupervised and supervised training approaches for the
soft fusion system. We start with unsupervised learning that leverages existing
quality metrics (HPSv2, CLIP-IQA, etc.) and self-consistency constraints.

Unsupervised Losses:
    - Quality-aware loss: Maximize predicted quality of fused image
    - Weight consistency loss: Encourage stable, non-trivial weight distributions
    - Entropy regularization: Prevent collapse to single expert
    - Smoothness loss: Encourage smooth spatial fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from typing import Dict, Tuple, Optional, List
import logging
from pathlib import Path
import json
from datetime import datetime


logger = logging.getLogger(__name__)


class UnsupervisedQMoELoss(nn.Module):
    """
    Unsupervised loss function for training Soft Q-MoE without ground truth.
    
    This loss combines multiple objectives:
    1. Quality-aware loss: Encourage high predicted quality scores
    2. Weight entropy: Prevent collapse to single expert
    3. Uncertainty regularization: Meaningful uncertainty estimates
    4. Weight diversity: Encourage meaningful expert contributions
    
    Args:
        weight_quality (float): Weight for quality maximization. Default: 1.0
        weight_entropy (float): Weight for entropy regularization. Default: 0.1
        weight_uncertainty (float): Weight for uncertainty regularization. Default: 0.05
        weight_diversity (float): Weight for weight diversity. Default: 0.1
    """
    
    def __init__(
        self,
        weight_quality: float = 1.0,
        weight_entropy: float = 0.1,
        weight_uncertainty: float = 0.05,
        weight_diversity: float = 0.1,
    ):
        super().__init__()
        self.weight_quality = weight_quality
        self.weight_entropy = weight_entropy
        self.weight_uncertainty = weight_uncertainty
        self.weight_diversity = weight_diversity
        
        self.epsilon = 1e-8
    
    def forward(
        self,
        fused_images: torch.Tensor,
        weights: torch.Tensor,
        uncertainty: torch.Tensor,
        quality_scores: torch.Tensor,
        source_images: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute unsupervised losses.
        
        Args:
            fused_images (torch.Tensor): Shape (batch, 3, H, W). Fused output.
            weights (torch.Tensor): Shape (batch, num_tools, 1, 1, 1). Expert weights.
            uncertainty (torch.Tensor): Shape (batch, num_tools). Uncertainty estimates.
            quality_scores (torch.Tensor): Shape (batch, num_tools). Input quality scores.
            source_images (torch.Tensor): Shape (batch, num_tools, 3, H, W). Source images.
        
        Returns:
            Dict[str, torch.Tensor]: Dictionary with individual losses and total loss.
        """
        batch_size, num_tools = weights.shape[0], weights.shape[1]
        
        losses = {}
        
        # =====================================================================
        # 1. Quality-Aware Loss: Maximize predicted quality
        # =====================================================================
        # Assume that fused image should have at least the median quality of inputs
        quality_scores_2d = quality_scores  # (batch, num_tools)
        median_quality = torch.median(quality_scores_2d, dim=1)[0]  # (batch,)
        
        # Weighted quality: fused image should ideally match best quality
        max_quality = quality_scores_2d.max(dim=1)[0]  # (batch,)
        
        # Encourage fused image to be at least as good as median
        # We use a heuristic: fused should at least match weighted average
        weighted_quality = (weights.squeeze() * quality_scores_2d).sum(dim=1)  # (batch,)
        
        # Maximize weighted quality (negative because we're minimizing loss)
        loss_quality = -weighted_quality.mean()
        
        losses["loss_quality"] = loss_quality
        
        # =====================================================================
        # 2. Weight Entropy Loss: Prevent collapse to single expert
        # =====================================================================
        # High entropy = diverse contributions, low entropy = single expert dominates
        weights_2d = weights.squeeze(-1).squeeze(-1).squeeze(-1)  # (batch, num_tools)
        
        # Shannon entropy: -sum(p * log(p))
        entropy = -(weights_2d * torch.log(weights_2d + self.epsilon)).sum(dim=1)  # (batch,)
        
        # Uniform distribution has maximum entropy of log(num_tools)
        max_entropy = torch.log(torch.tensor(num_tools, dtype=torch.float32, device=weights.device))
        
        # Normalize entropy to [0, 1]
        normalized_entropy = entropy / max_entropy
        
        # We want high entropy, so minimize (1 - entropy)
        loss_entropy = (1.0 - normalized_entropy).mean()
        
        losses["loss_entropy"] = loss_entropy
        
        # =====================================================================
        # 3. Weight Diversity Loss: Ensure meaningful contributions
        # =====================================================================
        # Minimum weight should not be too small (encourage all experts to contribute)
        # Maximum weight should not dominate too much
        
        min_weights = weights_2d.min(dim=1)[0]  # (batch,)
        max_weights = weights_2d.max(dim=1)[0]  # (batch,)
        
        # Penalize if any expert has near-zero weight
        loss_min_weight = F.relu(0.05 - min_weights).mean()  # Encourage min weight >= 0.05
        
        # Penalize if single expert dominates too much
        loss_max_weight = F.relu(max_weights - 0.7).mean()  # Cap max weight <= 0.7
        
        loss_diversity = loss_min_weight + loss_max_weight
        
        losses["loss_diversity"] = loss_diversity
        
        # =====================================================================
        # 4. Uncertainty Regularization: Meaningful uncertainty
        # =====================================================================
        # Uncertainty should correlate with weight: high uncertainty <-> low contribution
        # Compute correlation between uncertainty and weight inverse
        
        weight_variance = weights_2d.var(dim=1)  # (batch,)
        uncertainty_mean = uncertainty.mean(dim=1)  # (batch,)
        
        # When weights are diverse (high variance), uncertainty should be high
        # When weights are concentrated (low variance), uncertainty should be low
        expected_uncertainty = weight_variance / (weight_variance.max() + self.epsilon)
        
        # MSE between expected and actual uncertainty
        uncertainty_norm = uncertainty_mean / (uncertainty_mean.max() + self.epsilon)
        loss_uncertainty = F.mse_loss(uncertainty_norm, expected_uncertainty)
        
        losses["loss_uncertainty"] = loss_uncertainty
        
        # =====================================================================
        # 5. Spatial Smoothness Loss: Smooth transitions in fused image
        # =====================================================================
        # Encourage spatially smooth outputs (reduces artifacts)
        dx = torch.abs(fused_images[:, :, :, :-1] - fused_images[:, :, :, 1:]).mean()
        dy = torch.abs(fused_images[:, :, :-1, :] - fused_images[:, :, 1:, :]).mean()
        
        loss_smoothness = (dx + dy) * 0.01  # Small weight
        losses["loss_smoothness"] = loss_smoothness
        
        # =====================================================================
        # Total Loss
        # =====================================================================
        total_loss = (
            self.weight_quality * loss_quality +
            self.weight_entropy * loss_entropy +
            self.weight_uncertainty * loss_uncertainty +
            self.weight_diversity * loss_diversity +
            loss_smoothness
        )
        
        losses["total_loss"] = total_loss
        
        return losses


class SemiSupervisedQMoELoss(nn.Module):
    """
    Semi-supervised loss function combining unsupervised + supervised objectives.
    
    Uses a small amount of ground truth data (if available) along with unsupervised
    constraints. Falls back to unsupervised if GT is not available.
    
    Args:
        weight_quality (float): Weight for quality loss. Default: 1.0
        weight_lpips (float): Weight for LPIPS reconstruction loss. Default: 0.5
        weight_entropy (float): Weight for entropy regularization. Default: 0.1
        weight_uncertainty (float): Weight for uncertainty regularization. Default: 0.05
    """
    
    def __init__(
        self,
        weight_quality: float = 1.0,
        weight_lpips: float = 0.5,
        weight_entropy: float = 0.1,
        weight_uncertainty: float = 0.05,
    ):
        super().__init__()
        self.weight_quality = weight_quality
        self.weight_lpips = weight_lpips
        self.weight_entropy = weight_entropy
        self.weight_uncertainty = weight_uncertainty
        
        self.unsupervised_loss = UnsupervisedQMoELoss(
            weight_quality=weight_quality,
            weight_entropy=weight_entropy,
            weight_uncertainty=weight_uncertainty,
        )
        
        # Optional LPIPS model (lazy imported)
        self.lpips_model = None
        self.epsilon = 1e-8
    
    def _init_lpips(self, device: str):
        """Initialize LPIPS model if not already done."""
        if self.lpips_model is None:
            try:
                import lpips
                self.lpips_model = lpips.LPIPS(net="alex", verbose=False).to(device)
                self.lpips_model.eval()
                logger.info("LPIPS model initialized for supervised training")
            except ImportError:
                logger.warning("LPIPS not available, using unsupervised losses only")
    
    def forward(
        self,
        fused_images: torch.Tensor,
        weights: torch.Tensor,
        uncertainty: torch.Tensor,
        quality_scores: torch.Tensor,
        source_images: torch.Tensor,
        ground_truth: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute semi-supervised losses.
        
        Args:
            fused_images (torch.Tensor): Shape (batch, 3, H, W). Fused output.
            weights (torch.Tensor): Shape (batch, num_tools, 1, 1, 1). Expert weights.
            uncertainty (torch.Tensor): Shape (batch, num_tools). Uncertainty estimates.
            quality_scores (torch.Tensor): Shape (batch, num_tools). Input quality scores.
            source_images (torch.Tensor): Shape (batch, num_tools, 3, H, W). Source images.
            ground_truth (torch.Tensor, optional): Shape (batch, 3, H, W). GT images.
        
        Returns:
            Dict[str, torch.Tensor]: Dictionary with individual losses and total loss.
        """
        losses = {}
        
        # Start with unsupervised losses
        unsup_losses = self.unsupervised_loss(
            fused_images, weights, uncertainty, quality_scores, source_images
        )
        losses.update(unsup_losses)
        
        # Add supervised loss if GT available
        if ground_truth is not None:
            self._init_lpips(fused_images.device)
            
            # Normalize to [-1, 1] for LPIPS
            fused_norm = fused_images * 2 - 1
            gt_norm = ground_truth * 2 - 1
            
            if self.lpips_model is not None:
                with torch.no_grad():
                    lpips_loss = self.lpips_model(fused_norm, gt_norm).mean()
                losses["loss_lpips"] = lpips_loss
                
                # Combine with unsupervised
                total_loss = (
                    unsup_losses["total_loss"] +
                    self.weight_lpips * lpips_loss
                )
            else:
                # Fallback: simple L2 loss
                lpips_loss = F.mse_loss(fused_images, ground_truth)
                losses["loss_l2"] = lpips_loss
                total_loss = unsup_losses["total_loss"] + self.weight_lpips * lpips_loss
        else:
            total_loss = unsup_losses["total_loss"]
        
        losses["total_loss"] = total_loss
        
        return losses


class QMoETrainer:
    """
    Trainer class for Soft Q-MoE fusion module.
    
    Handles training loop, checkpointing, logging, and evaluation.
    
    Args:
        model (nn.Module): The SoftQMoEFusion module to train.
        feature_builder (nn.Module): The ToolFeatureBuilder module.
        loss_fn (nn.Module): Loss function (UnsupervisedQMoELoss or SemiSupervisedQMoELoss).
        optimizer (torch.optim.Optimizer): Optimizer (default: AdamW if None).
        device (str): Device to run on ("cuda" or "cpu").
        logger_obj: Logger object.
    """
    
    def __init__(
        self,
        model: nn.Module,
        feature_builder: nn.Module,
        loss_fn: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = "cuda",
        logger_obj=None,
        checkpoint_dir: Optional[Path] = None,
    ):
        self.model = model.to(device)
        self.feature_builder = feature_builder.to(device)
        self.loss_fn = loss_fn.to(device)
        self.device = device
        self.logger = logger_obj or logger
        
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else Path("./checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize optimizer
        if optimizer is None:
            params = list(model.parameters()) + list(feature_builder.parameters())
            self.optimizer = AdamW(params, lr=1e-4, weight_decay=1e-5)
        else:
            self.optimizer = optimizer
        
        # Training state
        self.train_history = {
            "epoch": [],
            "loss_total": [],
            "loss_quality": [],
            "loss_entropy": [],
            "loss_diversity": [],
            "loss_uncertainty": [],
        }
        
        self.best_loss = float('inf')
        self.patience_counter = 0
    
    def train_step(
        self,
        images: torch.Tensor,
        quality_scores: torch.Tensor,
        tool_ids: torch.Tensor,
        task_ids: torch.Tensor,
        stage_ids: torch.Tensor,
        memory_features: torch.Tensor,
        ground_truth: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            images (torch.Tensor): Shape (batch, num_tools, 3, H, W).
            quality_scores (torch.Tensor): Shape (batch, num_tools).
            tool_ids (torch.Tensor): Shape (batch, num_tools).
            task_ids (torch.Tensor): Shape (batch,).
            stage_ids (torch.Tensor): Shape (batch,).
            memory_features (torch.Tensor): Shape (batch, num_tools, 3).
            ground_truth (torch.Tensor, optional): Shape (batch, 3, H, W).
        
        Returns:
            Dict[str, float]: Dictionary with loss values.
        """
        self.model.train()
        self.feature_builder.train()
        
        # Move to device
        images = images.to(self.device)
        quality_scores = quality_scores.to(self.device)
        tool_ids = tool_ids.to(self.device)
        task_ids = task_ids.to(self.device)
        stage_ids = stage_ids.to(self.device)
        memory_features = memory_features.to(self.device)
        
        if ground_truth is not None:
            ground_truth = ground_truth.to(self.device)
        
        # Construct features
        raw_quality = quality_scores.unsqueeze(-1).expand(-1, -1, 5)
        
        tool_features = self.feature_builder(
            raw_quality=raw_quality,
            tool_ids=tool_ids,
            task_ids=task_ids,
            stage_ids=stage_ids,
            memory_features=memory_features,
        )
        
        # Forward pass
        fused_images, weights, uncertainty = self.model(images, tool_features)
        
        # Compute loss
        loss_dict = self.loss_fn(
            fused_images=fused_images,
            weights=weights,
            uncertainty=uncertainty,
            quality_scores=quality_scores,
            source_images=images,
            ground_truth=ground_truth,
        )
        
        total_loss = loss_dict["total_loss"]
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(self.feature_builder.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        # Return losses as scalars
        loss_dict_scalar = {k: v.item() if isinstance(v, torch.Tensor) else v 
                           for k, v in loss_dict.items()}
        
        return loss_dict_scalar
    
    @torch.no_grad()
    def eval_step(
        self,
        images: torch.Tensor,
        quality_scores: torch.Tensor,
        tool_ids: torch.Tensor,
        task_ids: torch.Tensor,
        stage_ids: torch.Tensor,
        memory_features: torch.Tensor,
        ground_truth: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Single evaluation step (no gradients).
        
        Args and Returns: Same as train_step
        """
        self.model.eval()
        self.feature_builder.eval()
        
        # Move to device
        images = images.to(self.device)
        quality_scores = quality_scores.to(self.device)
        tool_ids = tool_ids.to(self.device)
        task_ids = task_ids.to(self.device)
        stage_ids = stage_ids.to(self.device)
        memory_features = memory_features.to(self.device)
        
        if ground_truth is not None:
            ground_truth = ground_truth.to(self.device)
        
        # Construct features
        raw_quality = quality_scores.unsqueeze(-1).expand(-1, -1, 5)
        
        tool_features = self.feature_builder(
            raw_quality=raw_quality,
            tool_ids=tool_ids,
            task_ids=task_ids,
            stage_ids=stage_ids,
            memory_features=memory_features,
        )
        
        # Forward pass
        fused_images, weights, uncertainty = self.model(images, tool_features)
        
        # Compute loss
        loss_dict = self.loss_fn(
            fused_images=fused_images,
            weights=weights,
            uncertainty=uncertainty,
            quality_scores=quality_scores,
            source_images=images,
            ground_truth=ground_truth,
        )
        
        # Return scalars
        return {k: v.item() if isinstance(v, torch.Tensor) else v 
               for k, v in loss_dict.items()}
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "feature_builder_state": self.feature_builder.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "train_history": self.train_history,
        }
        
        # Save latest
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best checkpoint at epoch {epoch}")
        
        # Save periodic
        if epoch % 10 == 0:
            periodic_path = self.checkpoint_dir / f"epoch_{epoch:04d}.pt"
            torch.save(checkpoint, periodic_path)
    
    def load_checkpoint(self, checkpoint_path: Path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state"])
        self.feature_builder.load_state_dict(checkpoint["feature_builder_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.train_history = checkpoint["train_history"]
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
    
    def train_epoch(
        self,
        train_loader,
        eval_loader=None,
        max_epochs: int = 100,
        early_stopping_patience: int = 10,
    ):
        """
        Train for multiple epochs.
        
        Args:
            train_loader: DataLoader for training.
            eval_loader: DataLoader for evaluation (optional).
            max_epochs (int): Maximum number of epochs.
            early_stopping_patience (int): Early stopping patience.
        """
        for epoch in range(max_epochs):
            # Training
            train_losses = []
            for batch_idx, batch in enumerate(train_loader):
                losses = self.train_step(**batch)
                train_losses.append(losses)
                
                if batch_idx % 10 == 0:
                    self.logger.info(
                        f"Epoch {epoch+1}/{max_epochs}, Batch {batch_idx}: "
                        f"Total Loss = {losses['total_loss']:.6f}"
                    )
            
            # Average training losses
            avg_train_losses = {
                k: sum(d[k] for d in train_losses) / len(train_losses)
                for k in train_losses[0].keys()
            }
            
            # Evaluation
            if eval_loader is not None:
                eval_losses = []
                for batch in eval_loader:
                    losses = self.eval_step(**batch)
                    eval_losses.append(losses)
                
                avg_eval_losses = {
                    k: sum(d[k] for d in eval_losses) / len(eval_losses)
                    for k in eval_losses[0].keys()
                }
                
                self.logger.info(
                    f"Epoch {epoch+1} - Train Loss: {avg_train_losses['total_loss']:.6f}, "
                    f"Eval Loss: {avg_eval_losses['total_loss']:.6f}"
                )
                
                eval_total_loss = avg_eval_losses["total_loss"]
            else:
                eval_total_loss = avg_train_losses["total_loss"]
            
            # Update history
            self.train_history["epoch"].append(epoch + 1)
            for k, v in avg_train_losses.items():
                if k in self.train_history:
                    self.train_history[k].append(v)
            
            # Checkpointing and early stopping
            is_best = eval_total_loss < self.best_loss
            if is_best:
                self.best_loss = eval_total_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            self.save_checkpoint(epoch + 1, is_best=is_best)
            
            if self.patience_counter >= early_stopping_patience:
                self.logger.info(
                    f"Early stopping triggered at epoch {epoch+1} "
                    f"(patience: {early_stopping_patience})"
                )
                break
    
    def save_training_log(self):
        """Save training history to JSON."""
        log_path = self.checkpoint_dir / "training_log.json"
        with open(log_path, 'w') as f:
            json.dump(self.train_history, f, indent=2)
        self.logger.info(f"Saved training log to {log_path}")
