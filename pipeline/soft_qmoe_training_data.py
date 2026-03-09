"""
Training Data Utilities for Soft Q-MoE Fusion

This module provides utilities for creating training datasets from the 4KAgent
pipeline, including synthetic batch creation and data loaders.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import logging


logger = logging.getLogger(__name__)


class QMoETrainingDataset(Dataset):
    """
    Dataset for training Soft Q-MoE fusion module.
    
    Loads candidate tool outputs and their quality scores from a 4KAgent
    execution directory structure.
    
    Expected directory structure (output from 4KAgent):
    ```
    output_dir/
    ├── subtask_dir_1/
    │   ├── tool-tool_1/0-img/output.png
    │   ├── tool-tool_2/0-img/output.png
    │   └── ...
    ├── subtask_dir_2/
    │   ├── tool-tool_1/0-img/output.png
    │   └── ...
    └── quality_scores.json (optional: pre-computed scores)
    ```
    """
    
    def __init__(
        self,
        output_dir: Path,
        num_tools: int = 8,
        image_size: Tuple[int, int] = (512, 512),
        augment: bool = False,
        logger_obj=None,
    ):
        """
        Initialize dataset.
        
        Args:
            output_dir (Path): Root output directory from 4KAgent.
            num_tools (int): Number of tools to expect per subtask.
            image_size (Tuple): Target image size (H, W).
            augment (bool): Whether to apply data augmentation.
            logger_obj: Logger object.
        """
        self.output_dir = Path(output_dir)
        self.num_tools = num_tools
        self.image_size = image_size
        self.augment = augment
        self.logger = logger_obj or logger
        
        # Find all subtask directories
        self.subtask_dirs = sorted([
            d for d in self.output_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])
        
        self.logger.info(f"Found {len(self.subtask_dirs)} subtask directories")
        
        # Build index of valid samples
        self.samples = self._build_sample_index()
        
        if len(self.samples) == 0:
            self.logger.warning("No valid samples found!")
    
    def _build_sample_index(self) -> List[Dict]:
        """Build index of valid samples."""
        samples = []
        
        for subtask_dir in self.subtask_dirs:
            # Find tool directories
            tool_dirs = sorted([
                d for d in subtask_dir.iterdir()
                if d.is_dir() and d.name.startswith('tool-')
            ])
            
            if len(tool_dirs) < 2:  # Need at least 2 tools
                continue
            
            # Find output images
            images = []
            tool_names = []
            
            for tool_dir in tool_dirs[:self.num_tools]:
                img_path = tool_dir / "0-img" / "output.png"
                if img_path.exists():
                    images.append(img_path)
                    tool_names.append(tool_dir.name.replace("tool-", ""))
            
            if len(images) >= 2:
                sample = {
                    "subtask_dir": subtask_dir,
                    "image_paths": images,
                    "tool_names": tool_names,
                    "num_tools": len(images),
                }
                samples.append(sample)
        
        self.logger.info(f"Built index with {len(samples)} valid samples")
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a training sample."""
        sample = self.samples[idx]
        
        # Load images
        images = []
        for img_path in sample["image_paths"]:
            img = Image.open(img_path).convert("RGB")
            
            # Resize if needed
            if img.size != self.image_size:
                img = img.resize(self.image_size, Image.LANCZOS)
            
            # Convert to tensor
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
            
            images.append(img_tensor)
        
        # Stack into (num_tools, 3, H, W)
        images_tensor = torch.stack(images, dim=0)
        
        # Pad if fewer than num_tools
        if images_tensor.shape[0] < self.num_tools:
            padding = self.num_tools - images_tensor.shape[0]
            images_tensor = torch.cat([
                images_tensor,
                torch.zeros(padding, 3, *self.image_size, dtype=images_tensor.dtype)
            ], dim=0)
        
        # Create dummy quality scores (in real scenario, compute with hpsv2, etc.)
        # For now, use random scores as placeholder
        quality_scores = torch.rand(self.num_tools) * 0.5 + 0.5  # [0.5, 1.0]
        
        # Create tool IDs
        tool_ids = torch.arange(self.num_tools, dtype=torch.long)
        
        # Task ID (hardcoded as example, adjust based on your tasks)
        task_id = torch.tensor(0, dtype=torch.long)
        
        # Stage ID (early/mid/late)
        stage_id = torch.tensor(1, dtype=torch.long)
        
        # Memory features (dummy)
        memory_features = torch.zeros(self.num_tools, 3)
        
        return {
            "images": images_tensor,
            "quality_scores": quality_scores,
            "tool_ids": tool_ids,
            "task_ids": task_id.unsqueeze(0),
            "stage_ids": stage_id.unsqueeze(0),
            "memory_features": memory_features,
        }


class SyntheticQMoEDataset(Dataset):
    """
    Synthetic dataset for testing and training without requiring real 4KAgent outputs.
    
    Generates synthetic image collections and quality scores on-the-fly.
    Useful for initial experiments and debugging.
    """
    
    def __init__(
        self,
        num_samples: int = 100,
        num_tools: int = 8,
        num_tasks: int = 8,
        num_stages: int = 3,
        image_size: Tuple[int, int] = (256, 256),
        logger_obj=None,
    ):
        """
        Initialize synthetic dataset.
        
        Args:
            num_samples (int): Number of synthetic samples to generate.
            num_tools (int): Number of tools per sample.
            num_tasks (int): Number of task types.
            num_stages (int): Number of stages.
            image_size (Tuple): Image size (H, W).
            logger_obj: Logger object.
        """
        self.num_samples = num_samples
        self.num_tools = num_tools
        self.num_tasks = num_tasks
        self.num_stages = num_stages
        self.image_size = image_size
        self.logger = logger_obj or logger
        
        self.logger.info(
            f"Created synthetic dataset with {num_samples} samples "
            f"({num_tools} tools, {image_size[0]}x{image_size[1]} images)"
        )
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate a synthetic sample."""
        # Generate random images
        images = torch.rand(self.num_tools, 3, *self.image_size)
        
        # Add some structure (peaks for variety)
        for i in range(self.num_tools):
            x = torch.linspace(0, 2*np.pi, self.image_size[1])
            y = torch.linspace(0, 2*np.pi, self.image_size[0])
            xx, yy = torch.meshgrid(x, y, indexing='ij')
            
            pattern = torch.sin(xx + i) * torch.cos(yy + i)
            pattern = (pattern + 2) / 4  # Normalize to [0, 1]
            
            images[i, 0] += pattern * 0.3
        
        images = torch.clamp(images, 0, 1)
        
        # Generate quality scores (some correlation with image quality)
        quality_scores = torch.sigmoid(torch.randn(self.num_tools) + 0.5) * 0.5 + 0.5
        
        # Random IDs
        tool_ids = torch.randperm(self.num_tools)
        task_id = torch.tensor(torch.randint(0, self.num_tasks, (1,)).item(), dtype=torch.long)
        stage_id = torch.tensor(torch.randint(0, self.num_stages, (1,)).item(), dtype=torch.long)
        
        # Memory features
        memory_features = torch.rand(self.num_tools, 3)
        
        return {
            "images": images,
            "quality_scores": quality_scores,
            "tool_ids": tool_ids,
            "task_ids": task_id.unsqueeze(0),
            "stage_ids": stage_id.unsqueeze(0),
            "memory_features": memory_features,
        }


def create_data_loaders(
    dataset: Dataset,
    batch_size: int = 4,
    train_split: float = 0.8,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and eval data loaders from a dataset.
    
    Args:
        dataset (Dataset): Training dataset.
        batch_size (int): Batch size.
        train_split (float): Fraction of data for training.
        num_workers (int): Number of data loading workers.
        shuffle_train (bool): Whether to shuffle training data.
    
    Returns:
        Tuple[DataLoader, DataLoader]: Training and evaluation loaders.
    """
    num_samples = len(dataset)
    num_train = int(num_samples * train_split)
    num_eval = num_samples - num_train
    
    train_dataset, eval_dataset = torch.utils.data.random_split(
        dataset,
        [num_train, num_eval],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, eval_loader
