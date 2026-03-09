"""
Updated Soft Q-MoE Fusion with Flexible Task-Based Tool Handling

This module extends the original soft_qmoe_fusion.py to support:
- Variable number of tools per task
- Global tool ID scheme
- Task-specific tool filtering
- Dynamic weight network sizing

Key changes from original:
1. Uses tool_registry for global tool IDs
2. Accepts task_name to determine which tools are available
3. Outputs variable-sized weights based on task
4. Handles padding/masking intelligently
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from tool_registry import get_tool_registry, get_task_tool_ids, get_num_tools


class FlexibleToolFeatureBuilder(nn.Module):
    """
    Build feature vectors for variable number of tools per task.
    
    Features include:
    - Quality metrics (5 dims: NIQE, MUSIQ, CLIPIQA, HPSv2, BRISQUE)
    - Global tool embedding (varies based on actual tool)
    - Task embedding (8 dims, from num_tasks)
    - Stage embedding (8 dims, from num_stages)
    - Memory features (3 dims: failure_rate, quality_drop, recency)
    
    Total: 5 + tool_embedding_dim + 8 + 8 + 3 = 24 + tool_embedding_dim
    """
    
    def __init__(
        self,
        global_num_tools: int,
        num_tasks: int,
        num_stages: int,
        tool_embedding_dim: int = 16,
        quality_embedding_dim: int = 8,
    ):
        """
        Initialize the feature builder.
        
        Args:
            global_num_tools: Total unique tools across all tasks (from registry)
            num_tasks: Number of task types (degradations)
            num_stages: Number of pipeline stages
            tool_embedding_dim: Dimension of tool embeddings (default 16)
            quality_embedding_dim: Dimension for quality metric processing (default 8)
        """
        super().__init__()
        
        self.global_num_tools = global_num_tools
        self.num_tasks = num_tasks
        self.num_stages = num_stages
        self.tool_embedding_dim = tool_embedding_dim
        self.quality_embedding_dim = quality_embedding_dim
        
        # Global tool embeddings (one embedding per unique tool)
        self.tool_embeddings = nn.Embedding(global_num_tools, tool_embedding_dim)
        
        # Task embeddings
        self.task_embeddings = nn.Embedding(num_tasks, 8)
        
        # Stage embeddings
        self.stage_embeddings = nn.Embedding(num_stages, 8)
        
        # Quality metric embedding network
        # Input: 5 quality metrics → quality_embedding_dim
        self.quality_net = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, quality_embedding_dim),
        )
        
        # Final feature dimension
        self.feature_dim = (
            quality_embedding_dim +  # Quality processed
            tool_embedding_dim +      # Tool embedding
            8 +                       # Task embedding
            8 +                       # Stage embedding
            3                         # Memory features
        )
    
    def forward(
        self,
        quality_scores: torch.Tensor,  # (batch, num_tools) - raw quality metrics
        tool_ids: torch.Tensor,         # (batch, num_tools) - global tool IDs
        task_id: torch.Tensor,          # (batch,) - task ID
        stage_id: torch.Tensor,         # (batch,) - stage ID
        memory_features: Optional[torch.Tensor] = None,  # (batch, num_tools, 3)
    ) -> Tuple[torch.Tensor, int]:
        """
        Build feature vectors for each tool in each batch.
        
        Args:
            quality_scores: (batch, num_tools) quality values
            tool_ids: (batch, num_tools) global tool IDs
            task_id: (batch,) task IDs
            stage_id: (batch,) stage IDs
            memory_features: (batch, num_tools, 3) optional memory features
        
        Returns:
            features: (batch, num_tools, feature_dim)
            num_tools: actual number of tools in this batch
        """
        batch_size = quality_scores.shape[0]
        num_tools = quality_scores.shape[1]
        device = quality_scores.device
        
        # 1. Quality metric embedding
        # Input: (batch, num_tools, 5) - assuming quality_scores has quality metrics
        quality_embedded = self.quality_net(quality_scores.unsqueeze(-1).expand(-1, -1, 5))
        # Output: (batch, num_tools, quality_embedding_dim)
        
        # 2. Tool embeddings (using global tool IDs)
        tool_embedded = self.tool_embeddings(tool_ids)
        # Output: (batch, num_tools, tool_embedding_dim)
        
        # 3. Task embedding (repeat for all tools)
        task_embedded = self.task_embeddings(task_id)  # (batch, 8)
        task_embedded = task_embedded.unsqueeze(1).expand(-1, num_tools, -1)
        # Output: (batch, num_tools, 8)
        
        # 4. Stage embedding (repeat for all tools)
        stage_embedded = self.stage_embeddings(stage_id)  # (batch, 8)
        stage_embedded = stage_embedded.unsqueeze(1).expand(-1, num_tools, -1)
        # Output: (batch, num_tools, 8)
        
        # 5. Memory features or zeros if not provided
        if memory_features is None:
            memory_features = torch.zeros(
                batch_size, num_tools, 3,
                dtype=quality_scores.dtype,
                device=device
            )
        # Output: (batch, num_tools, 3)
        
        # Concatenate all features
        features = torch.cat([
            quality_embedded,      # quality_embedding_dim
            tool_embedded,         # tool_embedding_dim
            task_embedded,         # 8
            stage_embedded,        # 8
            memory_features,       # 3
        ], dim=-1)
        
        # Output: (batch, num_tools, feature_dim)
        assert features.shape[-1] == self.feature_dim, \
            f"Feature dimension mismatch: {features.shape[-1]} != {self.feature_dim}"
        
        return features, num_tools


class FlexibleQWeightNet(nn.Module):
    """
    Gate network that outputs variable-length weight vectors.
    
    For a given task with N tools, outputs:
    - Weights: (batch, N, 1, 1, 1) - softmax normalized, sums to 1
    - Uncertainty: (batch, N) - uncertainty estimates per tool
    """
    
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 32,
    ):
        """
        Initialize weight network.
        
        Args:
            feature_dim: Dimension of input features
            hidden_dim: Hidden dimension for MLP
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # MLP to process features and output 2 values per tool
        # (1 for weight logit, 1 for uncertainty)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),  # Output: [weight_logit, uncertainty_raw]
        )
    
    def forward(
        self,
        features: torch.Tensor,  # (batch, num_tools, feature_dim)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute weights and uncertainty for tools.
        
        Args:
            features: (batch, num_tools, feature_dim)
        
        Returns:
            weights: (batch, num_tools, 1, 1, 1) - normalized to sum to 1
            uncertainty: (batch, num_tools) - uncertainty per tool
        """
        batch_size, num_tools, feature_dim = features.shape
        
        # Reshape for MLP: (batch * num_tools, feature_dim)
        features_flat = features.reshape(-1, feature_dim)
        
        # Forward through network
        output = self.net(features_flat)  # (batch * num_tools, 2)
        
        # Split into weight logits and uncertainty
        weight_logits = output[:, 0]  # (batch * num_tools,)
        uncertainty_raw = output[:, 1]  # (batch * num_tools,)
        
        # Reshape back
        weight_logits = weight_logits.reshape(batch_size, num_tools)
        uncertainty_raw = uncertainty_raw.reshape(batch_size, num_tools)
        
        # Normalize weights with softmax
        weights = F.softmax(weight_logits, dim=1)  # (batch, num_tools)
        
        # Convert uncertainty to positive values with softplus
        uncertainty = F.softplus(uncertainty_raw)  # (batch, num_tools)
        
        # Reshape weights to broadcastable shape: (batch, num_tools, 1, 1, 1)
        weights = weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        return weights, uncertainty


class FlexibleFeatureFusionNet(nn.Module):
    """
    Fusion network that combines variable number of tool outputs.
    
    Uses a shared CNN encoder/decoder architecture:
    - Encoder: Processes all tools' images (stacked or concatenated)
    - Decoder: Reconstructs RGB output
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        feature_channels: int = 16,
    ):
        """
        Initialize fusion network.
        
        Args:
            in_channels: Input image channels (always 3 for RGB)
            out_channels: Output image channels (always 3 for RGB)
            feature_channels: Internal feature channels
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.feature_channels = feature_channels
        
        # Shared encoder (processes concatenated RGB images)
        # For N tools, input is (batch, 3*N, H, W)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels * 32, feature_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels, out_channels, kernel_size=3, padding=1),
        )
        
        # Decoder (same as encoder for now)
        self.decoder = nn.Sequential(
            nn.Conv2d(out_channels, feature_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feature_channels, out_channels, kernel_size=3, padding=1),
        )
    
    def forward(
        self,
        weighted_images: torch.Tensor,  # (batch, 3, H, W) - already weighted-summed
    ) -> torch.Tensor:
        """
        Fuse images through network.
        
        Args:
            weighted_images: (batch, 3, H, W) - pre-weighted and summed images
        
        Returns:
            fused_images: (batch, 3, H, W) - fused RGB output
        """
        # Process through encoder-decoder
        # Note: For simplicity, we can just apply decoder to the weighted sum
        fused = self.decoder(weighted_images)
        
        # Ensure output is in [0, 1] range
        fused = torch.clamp(fused, min=0.0, max=1.0)
        
        return fused


class FlexibleSoftQMoEFusion(nn.Module):
    """
    Master fusion module combining feature builder, weight network, and fusion network.
    
    Handles variable number of tools per task dynamically.
    """
    
    def __init__(
        self,
        global_num_tools: int,
        num_tasks: int,
        num_stages: int,
        feature_embedding_dim: int = 16,
        weight_net_hidden_dim: int = 32,
        fusion_feature_channels: int = 16,
    ):
        """
        Initialize the soft fusion module.
        
        Args:
            global_num_tools: Total unique tools across all tasks
            num_tasks: Number of task types
            num_stages: Number of pipeline stages
            feature_embedding_dim: Dimension of embeddings
            weight_net_hidden_dim: Weight network hidden dimension
            fusion_feature_channels: CNN feature channels
        """
        super().__init__()
        
        self.global_num_tools = global_num_tools
        self.num_tasks = num_tasks
        self.num_stages = num_stages
        
        # Feature builder
        self.feature_builder = FlexibleToolFeatureBuilder(
            global_num_tools=global_num_tools,
            num_tasks=num_tasks,
            num_stages=num_stages,
            tool_embedding_dim=feature_embedding_dim,
        )
        
        # Weight network
        self.weight_net = FlexibleQWeightNet(
            feature_dim=self.feature_builder.feature_dim,
            hidden_dim=weight_net_hidden_dim,
        )
        
        # Fusion network
        self.fusion_net = FlexibleFeatureFusionNet(
            in_channels=3,
            out_channels=3,
            feature_channels=fusion_feature_channels,
        )
    
    def forward(
        self,
        candidate_images: torch.Tensor,  # (batch, num_tools, 3, H, W)
        quality_scores: List[float],     # [score1, score2, ...] for each tool
        tool_ids: torch.Tensor,          # (batch, num_tools) global tool IDs
        task_id: int,                    # Single task ID
        stage_id: int,                   # Single stage ID
        memory_features: Optional[torch.Tensor] = None,  # (batch, num_tools, 3)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply soft Q-MoE fusion to candidate images.
        
        Args:
            candidate_images: (batch, num_tools, 3, H, W)
            quality_scores: List of quality scores (one per tool)
            tool_ids: (batch, num_tools) global tool indices
            task_id: Which task (degradation) we're solving
            stage_id: Which stage of pipeline we're in
            memory_features: Optional historical memory
        
        Returns:
            fused_images: (batch, 3, H, W) - fused output
            weights: (batch, num_tools, 1, 1, 1) - soft selection weights
        """
        batch_size, num_tools, _, H, W = candidate_images.shape
        device = candidate_images.device
        
        # Convert quality scores to tensor
        quality_tensor = torch.tensor(
            quality_scores * batch_size,  # Repeat for batch
            dtype=torch.float32,
            device=device
        ).reshape(batch_size, num_tools, 1).expand(-1, -1, 5)
        
        # Create batch tensors for task and stage IDs
        task_ids = torch.full(
            (batch_size,), task_id, dtype=torch.long, device=device
        )
        stage_ids = torch.full(
            (batch_size,), stage_id, dtype=torch.long, device=device
        )
        
        # Build features
        features, actual_num_tools = self.feature_builder(
            quality_scores=quality_tensor[:, :, 0],  # Use first channel
            tool_ids=tool_ids,
            task_id=task_ids,
            stage_id=stage_ids,
            memory_features=memory_features,
        )
        
        # Get weights
        weights, uncertainty = self.weight_net(features)
        # weights: (batch, num_tools, 1, 1, 1)
        # uncertainty: (batch, num_tools)
        
        # Apply weights to images
        weighted_images = (
            candidate_images * weights
        ).sum(dim=1)  # (batch, 3, H, W)
        
        # Fuse
        fused_images = self.fusion_net(weighted_images)
        
        return fused_images, weights


class FlexibleSoftMoEFusionPipeline(nn.Module):
    """
    High-level pipeline for soft Q-MoE fusion in 4KAgent.
    
    Automatically handles:
    - Tool count per task
    - Task-specific tool filtering
    - Hard selection fallback
    - Logging and monitoring
    """
    
    def __init__(
        self,
        global_num_tools: int,
        num_tasks: int,
        num_stages: int,
        use_soft_fusion: bool = True,
        device: str = "cpu",
        logger_obj=None,
    ):
        """
        Initialize the pipeline.
        
        Args:
            global_num_tools: Total unique tools across all tasks
            num_tasks: Number of task types
            num_stages: Number of pipeline stages
            use_soft_fusion: Whether to use soft fusion (vs. hard selection)
            device: Device to run on
            logger_obj: Logger for logging info
        """
        super().__init__()
        
        self.global_num_tools = global_num_tools
        self.num_tasks = num_tasks
        self.num_stages = num_stages
        self.use_soft_fusion = use_soft_fusion
        self.device = device
        self.logger = logger_obj
        
        # Initialize fusion module
        self.soft_moe_fusion = FlexibleSoftQMoEFusion(
            global_num_tools=global_num_tools,
            num_tasks=num_tasks,
            num_stages=num_stages,
        ).to(device)
        
        self.feature_builder = self.soft_moe_fusion.feature_builder
    
    def forward(
        self,
        candidate_images: torch.Tensor,
        quality_scores: List[float],
        tool_ids: torch.Tensor,
        task_id: int,
        stage_id: int,
        memory_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Execute soft fusion pipeline.
        
        Args:
            candidate_images: (batch, num_tools, 3, H, W)
            quality_scores: List of quality scores per tool
            tool_ids: (batch, num_tools) global tool IDs
            task_id: Task (degradation) ID
            stage_id: Pipeline stage ID
            memory_features: Optional historical memory
        
        Returns:
            fused_image: (batch, 3, H, W)
            soft_weights: (batch, num_tools, 1, 1, 1) soft fusion weights
            metadata: Dict with fusion info
        """
        metadata = {}
        
        if not self.use_soft_fusion or candidate_images.shape[1] <= 1:
            # Fallback to hard selection
            if self.logger:
                self.logger.info("Using hard selection (soft fusion disabled or single tool)")
            
            # Find best tool by quality
            best_idx = quality_scores.index(max(quality_scores))
            fused_image = candidate_images[:, best_idx, :, :, :]
            
            # Create dummy weights for consistency
            num_tools = candidate_images.shape[1]
            weights = torch.zeros(
                candidate_images.shape[0], num_tools, 1, 1, 1,
                device=self.device
            )
            weights[:, best_idx, 0, 0, 0] = 1.0
            
            metadata["method"] = "hard_selection"
            metadata["selected_tool_idx"] = best_idx
            
        else:
            # Soft fusion
            fused_image, weights = self.soft_moe_fusion(
                candidate_images=candidate_images,
                quality_scores=quality_scores,
                tool_ids=tool_ids,
                task_id=task_id,
                stage_id=stage_id,
                memory_features=memory_features,
            )
            
            metadata["method"] = "soft_fusion"
            metadata["weights"] = weights[0, :, 0, 0, 0].detach().cpu().numpy().tolist()
        
        return fused_image, weights, metadata


if __name__ == "__main__":
    # Test flexible architecture
    registry = get_tool_registry()
    print(registry.summary())
    
    # Test with denoising task (6 tools)
    task_name = "denoising"
    tool_ids_for_task = get_task_tool_ids(task_name)
    num_tools_for_task = len(tool_ids_for_task)
    
    print(f"\nTesting with task '{task_name}' ({num_tools_for_task} tools)")
    print(f"Tool IDs: {tool_ids_for_task}")
    
    # Create model
    model = FlexibleSoftQMoEFusion(
        global_num_tools=registry.get_num_tools(),
        num_tasks=len(registry.get_tasks()),
        num_stages=3,
    )
    
    # Create test data
    batch_size = 2
    H, W = 256, 256
    
    candidate_images = torch.randn(batch_size, num_tools_for_task, 3, H, W)
    quality_scores = [0.7 + 0.1 * i for i in range(num_tools_for_task)]
    tool_ids = torch.tensor([tool_ids_for_task] * batch_size, dtype=torch.long)
    task_id = 3  # denoising ID
    stage_id = 1  # mid stage
    
    # Forward pass
    fused, weights = model(
        candidate_images=candidate_images,
        quality_scores=quality_scores,
        tool_ids=tool_ids,
        task_id=task_id,
        stage_id=stage_id,
    )
    
    print(f"\nFused output shape: {fused.shape}")
    print(f"Weights shape: {weights.shape}")
    print(f"Weights (batch 0): {weights[0, :, 0, 0, 0]}")
    print(f"Weights sum: {weights[0, :, 0, 0, 0].sum():.4f}")
