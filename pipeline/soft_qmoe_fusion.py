"""
Soft Q-MoE (Quality-Aware Mixture of Experts) Feature-Space Image Fusion Module

This module implements a learnable image fusion system that combines multiple tool outputs
using quality-aware weighted averaging in feature space.

Components:
    - ToolFeatureBuilder: Constructs feature vectors from quality metrics and context
    - QWeightNet: Gate network for computing soft weights and uncertainty
    - FeatureFusionNet: Feature-space image mixer with shared encoder/decoder
    - SoftQMoEFusion: Master wrapper combining weight computation and fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import logging


logger = logging.getLogger(__name__)


class ToolFeatureBuilder(nn.Module):
    """
    Constructs feature vectors for tools by combining quality metrics with learned embeddings.
    
    This module takes raw quality scores from multiple evaluation metrics and combines them
    with learned task/stage context and historical memory features to create a comprehensive
    feature representation for each tool.
    
    Args:
        num_tools (int): Number of tools in the toolbox.
        num_tasks (int): Number of distinct tasks (e.g., denoise, deblur, derain).
        num_stages (int): Number of execution stages (e.g., early, mid, late).
        tool_embedding_dim (int): Dimension of tool identity embeddings. Default: 16
        task_embedding_dim (int): Dimension of task context embeddings. Default: 8
        stage_embedding_dim (int): Dimension of stage context embeddings. Default: 8
    """
    
    def __init__(
        self,
        num_tools: int,
        num_tasks: int,
        num_stages: int,
        tool_embedding_dim: int = 16,
        task_embedding_dim: int = 8,
        stage_embedding_dim: int = 8,
    ):
        super().__init__()
        self.num_tools = num_tools
        self.num_tasks = num_tasks
        self.num_stages = num_stages
        
        # Learned embeddings for context
        self.tool_embedding = nn.Embedding(num_tools, tool_embedding_dim)
        self.task_embedding = nn.Embedding(num_tasks, task_embedding_dim)
        self.stage_embedding = nn.Embedding(num_stages, stage_embedding_dim)
        
        self.tool_embedding_dim = tool_embedding_dim
        self.task_embedding_dim = task_embedding_dim
        self.stage_embedding_dim = stage_embedding_dim
        
        # Output feature dimension: 5 (quality) + 16 (tool) + 8 (task) + 8 (stage) + 3 (memory)
        self.output_dim = 5 + tool_embedding_dim + task_embedding_dim + stage_embedding_dim + 3
    
    def forward(
        self,
        raw_quality: torch.Tensor,
        tool_ids: torch.Tensor,
        task_ids: torch.Tensor,
        stage_ids: torch.Tensor,
        memory_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass to construct tool feature vectors.
        
        Args:
            raw_quality (torch.Tensor): Shape (batch, num_tools, 5). Raw quality metrics
                (HPSv2, CLIP-IQA, MUSIQ, normalized NIQE, base Q score).
            tool_ids (torch.Tensor): Shape (batch, num_tools). Tool indices (LongTensor).
            task_ids (torch.Tensor): Shape (batch,). Task indices (LongTensor).
            stage_ids (torch.Tensor): Shape (batch,). Stage indices (LongTensor).
            memory_features (torch.Tensor): Shape (batch, num_tools, 3). Historical memory
                (failure rate, avg quality drop, recency of failure).
        
        Returns:
            torch.Tensor: Shape (batch, num_tools, 40). Concatenated feature vectors.
        """
        batch_size, num_tools, _ = raw_quality.shape
        
        # Get embeddings for tool identity
        tool_emb = self.tool_embedding(tool_ids)  # (batch, num_tools, tool_embedding_dim)
        
        # Get embeddings for task and stage, then expand to match num_tools dimension
        task_emb = self.task_embedding(task_ids)  # (batch, task_embedding_dim)
        task_emb = task_emb.unsqueeze(1).expand(batch_size, num_tools, -1)  # (batch, num_tools, task_embedding_dim)
        
        stage_emb = self.stage_embedding(stage_ids)  # (batch, stage_embedding_dim)
        stage_emb = stage_emb.unsqueeze(1).expand(batch_size, num_tools, -1)  # (batch, num_tools, stage_embedding_dim)
        
        # Concatenate all features along the last dimension
        tool_features = torch.cat(
            [raw_quality, tool_emb, task_emb, stage_emb, memory_features],
            dim=-1
        )  # (batch, num_tools, 5 + 16 + 8 + 8 + 3 = 40)
        
        return tool_features


class QWeightNet(nn.Module):
    """
    Gate network for computing quality-aware soft weights and uncertainty estimates.
    
    This network takes per-tool feature vectors and outputs adjusted logits that serve
    as soft weights for the mixture of experts. It also estimates uncertainty for each tool.
    
    The output weights are computed such that:
        1. Raw logit μ is computed from features
        2. Uncertainty σ is computed and constrained to be positive via softplus
        3. Adjusted logit is computed as μ / (σ + ε)
        4. Final weights are softmax of adjusted logits across the tool dimension
    
    Args:
        feature_dim (int): Dimension of input feature vectors. Default: 48
        hidden_dim (int): Hidden dimension of the MLP gate. Default: 32
    """
    
    def __init__(
        self,
        feature_dim: int = 48,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.epsilon = 1e-6
        
        # MLP gate network (applied per tool)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),  # Output: [μ, σ_raw]
        )
    
    def forward(self, tool_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute soft weights and uncertainty from tool features.
        
        Args:
            tool_features (torch.Tensor): Shape (batch, num_tools, feature_dim).
                Concatenated quality metrics and context embeddings.
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - weights: Shape (batch, num_tools, 1, 1, 1). Softmax-normalized weights.
                - uncertainty: Shape (batch, num_tools). Per-tool uncertainty estimates.
        """
        batch_size, num_tools, feature_dim = tool_features.shape
        
        # Apply MLP independently to each tool's features
        logits = self.mlp(tool_features)  # (batch, num_tools, 2)
        
        mu = logits[..., 0]  # (batch, num_tools) - unconstrained logit
        sigma_raw = logits[..., 1]  # (batch, num_tools) - raw uncertainty
        
        # Ensure uncertainty is strictly positive
        sigma = F.softplus(sigma_raw)  # (batch, num_tools)
        
        # Compute adjusted logits: μ / (σ + ε)
        adjusted_mu = mu / (sigma + self.epsilon)  # (batch, num_tools)
        
        # Apply softmax across tool dimension to get final weights
        weights_2d = F.softmax(adjusted_mu, dim=1)  # (batch, num_tools)
        
        # Expand to (batch, num_tools, 1, 1, 1) for broadcasting with images/features
        weights = weights_2d.view(batch_size, num_tools, 1, 1, 1)
        
        return weights, sigma


class FeatureFusionNet(nn.Module):
    """
    Feature-space image mixer using shared encoder/decoder architecture.
    
    This network encodes multiple tool outputs into a shared feature space, fuses them
    using quality-aware weights, and decodes the fused features back to image space.
    
    Architecture:
        - Encoder: 3 lightweight convolutional layers (shared across all tools)
        - Decoder: Symmetric design to bring fused features back to RGB
    
    Args:
        in_channels (int): Number of input image channels (default: 3 for RGB).
        feature_channels (int): Number of feature channels in intermediate layers (default: 16).
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        feature_channels: int = 16,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.feature_channels = feature_channels
        
        # Shared encoder: same weights applied to all tools' images
        self.shared_encoder = nn.Sequential(
            nn.Conv2d(in_channels, feature_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels, feature_channels * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels * 2, feature_channels * 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        
        # Decoder: reverses the encoder
        self.decoder = nn.Sequential(
            nn.Conv2d(feature_channels * 2, feature_channels * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels * 2, feature_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels, in_channels, kernel_size=3, padding=1),
        )
    
    def forward(
        self,
        images: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse multiple images using quality-aware weights in feature space.
        
        Args:
            images (torch.Tensor): Shape (batch, num_tools, 3, H, W). Input images from tools.
            weights (torch.Tensor): Shape (batch, num_tools, 1, 1, 1). Soft weights per tool.
        
        Returns:
            torch.Tensor: Shape (batch, 3, H, W). Fused RGB image.
        """
        batch_size, num_tools, channels, height, width = images.shape
        
        # Reshape images to process all tools at once
        # (batch, num_tools, 3, H, W) -> (batch * num_tools, 3, H, W)
        images_reshaped = images.view(batch_size * num_tools, channels, height, width)
        
        # Pass through shared encoder
        features = self.shared_encoder(images_reshaped)  # (batch * num_tools, feature_channels*2, H, W)
        
        # Reshape back to (batch, num_tools, feature_channels*2, H, W)
        _, feat_channels, feat_height, feat_width = features.shape
        features = features.view(batch_size, num_tools, feat_channels, feat_height, feat_width)
        
        # Multiply each tool's features by its weight and sum
        fused_features = torch.sum(
            features * weights,
            dim=1
        )  # (batch, feature_channels*2, H, W)
        
        # Pass fused features through decoder
        fused_image = self.decoder(fused_features)  # (batch, 3, H, W)
        
        # Clip to valid image range
        fused_image = torch.clamp(fused_image, 0.0, 1.0)
        
        return fused_image


class SoftQMoEFusion(nn.Module):
    """
    Master wrapper combining QWeightNet and FeatureFusionNet.
    
    This module orchestrates the complete soft fusion pipeline:
        1. Takes tool features and images
        2. Computes quality-aware soft weights via QWeightNet
        3. Fuses images in feature space via FeatureFusionNet
        4. Returns the final fused image
    
    Args:
        feature_dim (int): Dimension of input features (default: 40).
        weight_net_hidden_dim (int): Hidden dimension of weight gate network (default: 32).
        fusion_feature_channels (int): Feature channels in fusion encoder/decoder (default: 16).
    """
    
    def __init__(
        self,
        feature_dim: int = 40,
        weight_net_hidden_dim: int = 32,
        fusion_feature_channels: int = 16,
    ):
        super().__init__()
        
        self.qweight_net = QWeightNet(
            feature_dim=feature_dim,
            hidden_dim=weight_net_hidden_dim,
        )
        
        self.fusion_net = FeatureFusionNet(
            in_channels=3,
            feature_channels=fusion_feature_channels,
        )
    
    def forward(
        self,
        images: torch.Tensor,
        tool_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fuse multiple tool outputs using quality-aware soft mixture.
        
        Args:
            images (torch.Tensor): Shape (batch, num_tools, 3, H, W). RGB images from tools.
            tool_features (torch.Tensor): Shape (batch, num_tools, feature_dim).
                Output from ToolFeatureBuilder.
        
        Returns:f
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - fused_image: Shape (batch, 3, H, W). Final fused RGB image.
                - weights: Shape (batch, num_tools, 1, 1, 1). Soft weights assigned to each tool.
                - uncertainty: Shape (batch, num_tools). Uncertainty estimates for each tool.
        """
        # Compute soft weights and uncertainty
        weights, uncertainty = self.qweight_net(tool_features)
        
        # Fuse images using the computed weights
        fused_image = self.fusion_net(images, weights)
        
        return fused_image, weights, uncertainty


# ============================================================================
# Integration Utilities
# ============================================================================

class SoftMoEFusionPipeline:
    """
    High-level utility for integrating soft fusion into the main 4KAgent pipeline.
    
    This class handles the orchestration of feature building, weight computation,
    and fusion, with easy toggling between soft fusion and hard selection.
    
    Example:
        >>> fusion_pipeline = SoftMoEFusionPipeline(
        ...     num_tools=8,
        ...     num_tasks=8,
        ...     num_stages=3,
        ...     use_soft_fusion=True,
        ... )
        >>> fused_img, weights = fusion_pipeline(
        ...     candidate_images=candidate_imgs,  # (batch, num_tools, 3, H, W)
        ...     quality_scores=hps_scores,        # list of floats
        ...     tool_ids=torch.tensor([...]),
        ...     task_id=task_idx,
        ...     stage_id=stage_idx,
        ...     memory_features=mem_feats,
        ... )
    """
    
    def __init__(
        self,
        num_tools: int,
        num_tasks: int,
        num_stages: int,
        use_soft_fusion: bool = True,
        device: str = "cuda",
        logger_obj=None,
    ):
        """
        Initialize the soft fusion pipeline.
        
        Args:
            num_tools (int): Number of tools in the toolbox.
            num_tasks (int): Number of distinct tasks.
            num_stages (int): Number of execution stages.
            use_soft_fusion (bool): If True, use soft fusion. If False, use hard selection.
            device (str): Device to run modules on ("cuda" or "cpu").
            logger_obj: Logger object for logging. If None, uses module logger.
        """
        self.num_tools = num_tools
        self.num_tasks = num_tasks
        self.num_stages = num_stages
        self.use_soft_fusion = use_soft_fusion
        self.device = device
        self.logger = logger_obj or logger
        
        if use_soft_fusion:
            self.feature_builder = ToolFeatureBuilder(
                num_tools=num_tools,
                num_tasks=num_tasks,
                num_stages=num_stages,
            ).to(device)
            
            self.soft_moe_fusion = SoftQMoEFusion(
                feature_dim=40,  # 5 + 16 + 8 + 8 + 3
                weight_net_hidden_dim=32,
                fusion_feature_channels=16,
            ).to(device)
    
    def __call__(
        self,
        candidate_images: torch.Tensor,
        quality_scores: list,
        tool_ids: torch.Tensor,
        task_id: int,
        stage_id: int,
        memory_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Execute soft fusion or hard selection based on pipeline configuration.
        
        Args:
            candidate_images (torch.Tensor): Shape (batch, num_tools, 3, H, W) or (num_tools, 3, H, W).
            quality_scores (list): List of quality scores for each tool (one per tool).
            tool_ids (torch.Tensor): Tool indices. Shape (batch, num_tools) or (num_tools,).
            task_id (int): Task index.
            stage_id (int): Stage index.
            memory_features (torch.Tensor, optional): Historical features. Shape (batch, num_tools, 3)
                or (num_tools, 3). If None, defaults to zeros.
        
        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]:
                - output_image: The fused image or best candidate.
                - weights: Soft weights (None if hard selection).
        """
        # Handle unbatched inputs
        if candidate_images.dim() == 4:
            candidate_images = candidate_images.unsqueeze(0)
            tool_ids = tool_ids.unsqueeze(0)
            if memory_features is not None and memory_features.dim() == 2:
                memory_features = memory_features.unsqueeze(0)
        
        batch_size = candidate_images.shape[0]
        candidate_images = candidate_images.to(self.device).float()
        
        if not self.use_soft_fusion:
            # Hard selection: pick image with highest quality score
            best_idx = int(torch.tensor(quality_scores).argmax())
            output_image = candidate_images[0, best_idx:best_idx+1]  # Keep batch dim
            self.logger.info(f"Hard selection: tool {best_idx} with score {quality_scores[best_idx]:.4f}")
            return output_image, None
        
        # Soft fusion path
        tool_ids = tool_ids.to(self.device, dtype=torch.long)
        
        # Convert quality scores to tensor
        quality_tensor = torch.tensor(quality_scores, dtype=torch.float32, device=self.device)
        # Ensure shape (batch, num_tools, 1)
        quality_tensor = quality_tensor.view(batch_size, -1, 1) if batch_size > 1 else quality_tensor.view(1, -1, 1)
        
        if memory_features is None:
            memory_features = torch.zeros(
                batch_size, self.num_tools, 3,
                dtype=torch.float32, device=self.device
            )
        else:
            memory_features = memory_features.to(self.device).float()
        
        # Build consolidated quality feature tensor (batch, num_tools, 5)
        # Assuming quality_scores are the base Q scores, expand with dummy metrics if needed
        raw_quality = torch.cat(
            [quality_tensor] * 5,
            dim=-1
        )  # Repeat for 5 dimensions (HPSv2, CLIP-IQA, MUSIQ, NIQE, base Q)
        
        # Build task and stage tensors
        task_ids = torch.full((batch_size,), task_id, dtype=torch.long, device=self.device)
        stage_ids = torch.full((batch_size,), stage_id, dtype=torch.long, device=self.device)
        
        # Construct tool features
        tool_features = self.feature_builder(
            raw_quality=raw_quality,
            tool_ids=tool_ids,
            task_ids=task_ids,
            stage_ids=stage_ids,
            memory_features=memory_features,
        )
        
        # Execute soft fusion
        fused_image, weights, uncertainty = self.soft_moe_fusion(
            images=candidate_images,
            tool_features=tool_features,
        )
        
        self.logger.info(
            f"Soft fusion applied. Weights: {weights.squeeze().detach().cpu().numpy()}, "
            f"Uncertainty: {uncertainty.squeeze().detach().cpu().numpy()}"
        )
        
        return fused_image, weights


# ============================================================================
# Example Integration Code (commented out template)
# ============================================================================

"""
# ===== INTEGRATION SNIPPET FOR the4kagent_pipeline.py =====
# Place this in your The4KAgent class after evaluate_tool_result_onetime()

def soft_fusion_module_init(self):
    '''Initialize soft fusion if enabled. Call this in __init__.'''
    self.use_soft_fusion = True  # Toggle here
    
    if self.use_soft_fusion:
        self.soft_moe_pipeline = SoftMoEFusionPipeline(
            num_tools=len(self.toolbox),  # Or however you track num tools
            num_tasks=8,  # Adjust based on your task set
            num_stages=3,  # Adjust based on your stages
            use_soft_fusion=True,
            device=self.device,  # "cuda" or "cpu"
            logger_obj=self.workflow_logger,
        )

def fuse_images_soft_qmoe(
    self,
    candidate_paths: list,
    quality_scores: list,
    tool_ids: list,
    task_id: int = 0,
    stage_id: int = 0,
) -> Tuple[str, float]:
    '''
    Fuse candidate images using soft Q-MoE if enabled, else hard selection.
    
    Args:
        candidate_paths: List of image file paths
        quality_scores: List of quality scores (one per candidate)
        tool_ids: List of tool indices
        task_id: Current task index
        stage_id: Current stage index
    
    Returns:
        (fused_image_path, best_score)
    '''
    if not self.use_soft_fusion:
        # Fallback to hard selection (existing logic)
        best_idx = quality_scores.index(max(quality_scores))
        return candidate_paths[best_idx], quality_scores[best_idx]
    
    from PIL import Image
    import numpy as np
    
    # Load images as tensors
    images = []
    for path in candidate_paths:
        img = Image.open(path).convert("RGB")
        img_array = np.array(img, dtype=np.float32) / 255.0
        images.append(torch.from_numpy(img_array).permute(2, 0, 1))
    
    # Stack into (num_tools, 3, H, W)
    images_tensor = torch.stack(images, dim=0)
    
    tool_ids_tensor = torch.tensor(tool_ids, dtype=torch.long)
    
    # Call the fusion pipeline
    fused_image, weights = self.soft_moe_pipeline(
        candidate_images=images_tensor,
        quality_scores=quality_scores,
        tool_ids=tool_ids_tensor,
        task_id=task_id,
        stage_id=stage_id,
    )
    
    # Convert back to PIL and save
    fused_array = (fused_image[0].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
    fused_pil = Image.fromarray(fused_array)
    
    output_path = os.path.join(self.output_dir, "fused_soft_qmoe.png")
    fused_pil.save(output_path)
    
    # Compute score of fused image (using your existing scoring method)
    fused_score = hpsv2.score(output_path, self.image_description, hps_version="v2.1")[0]
    
    return output_path, float(fused_score)
"""
