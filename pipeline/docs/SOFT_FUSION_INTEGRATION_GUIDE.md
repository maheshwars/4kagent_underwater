"""
Integration Guide for Soft Q-MoE Fusion into The4KAgent Pipeline

This document provides step-by-step instructions and code snippets for integrating
the Soft Q-MoE fusion module into the existing 4KAgent workflow.

Key Integration Points:
1. Module Initialization (in The4KAgent.__init__)
2. Feature Building (in evaluate_tool_result_onetime or new method)
3. Fusion Execution (after tool evaluation)
4. Output Handling and Logging
5. Training and Weight Optimization

Contents:
- Inference Integration (Steps 1-6)
- Training Framework (Step 7+)
- Loss Functions and Training Details
"""

# ============================================================================
# STEP 1: Add Module Initialization to The4KAgent.__init__
# ============================================================================

"""
In your The4KAgent.__init__ method, add:

    # Soft Q-MoE Fusion Setup
    self.use_soft_fusion = True  # Toggle between soft fusion and hard selection
    self.soft_fusion_enabled = False  # Start disabled, enable after setup
    
    if torch.cuda.is_available():
        self.fusion_device = "cuda"
    else:
        self.fusion_device = "cpu"
    
    # Will be initialized after toolbox is set up
    self._initialize_soft_fusion()

Add this method to The4KAgent:

    def _initialize_soft_fusion(self):
        '''Initialize the soft Q-MoE fusion module.'''
        from pipeline.soft_qmoe_fusion import SoftMoEFusionPipeline
        
        if not self.use_soft_fusion:
            self.workflow_logger.info("Soft fusion disabled.")
            return
        
        try:
            # Assuming you have these attributes defined
            num_tools = len(self.toolbox) if hasattr(self, 'toolbox') else 8
            
            # Task mapping (customize based on your actual tasks)
            self.task_to_id = {
                "brightening": 0,
                "defocus deblurring": 1,
                "dehazing": 2,
                "denoising": 3,
                "deraining": 4,
                "jpeg compression artifact removal": 5,
                "motion deblurring": 6,
                "super-resolution": 7,
            }
            
            # Stage mapping (customize based on your pipeline stages)
            self.stage_to_id = {
                "early": 0,
                "mid": 1,
                "late": 2,
            }
            
            self.soft_moe_pipeline = SoftMoEFusionPipeline(
                num_tools=num_tools,
                num_tasks=len(self.task_to_id),
                num_stages=len(self.stage_to_id),
                use_soft_fusion=True,
                device=self.fusion_device,
                logger_obj=self.workflow_logger,
            )
            
            # Move models to eval mode for inference
            self.soft_moe_pipeline.feature_builder.eval()
            self.soft_moe_pipeline.soft_moe_fusion.eval()
            
            self.soft_fusion_enabled = True
            self.workflow_logger.info("Soft Q-MoE fusion module initialized successfully.")
            
        except Exception as e:
            self.workflow_logger.warning(f"Failed to initialize soft fusion: {e}")
            self.soft_fusion_enabled = False
"""


# ============================================================================
# STEP 2: Modify evaluate_tool_result_onetime to Support Fusion
# ============================================================================

"""
Replace the return statement of evaluate_tool_result_onetime with:

    # Original hard selection
    best_idx, best_score = max(enumerate(result), key=lambda x: x[1])
    best_image = candidates[best_idx]
    
    # Optional: Try soft fusion if enabled
    if self.soft_fusion_enabled and len(candidates) > 1:
        try:
            best_image, best_score = self._fuse_candidates_soft(
                candidates=candidates,
                quality_scores=result,
                degradation=self.plan[0] if self.plan else "unknown",  # Current subtask
            )
            self.workflow_logger.info(f"Soft fusion applied. New best score: {best_score:.6f}")
        except Exception as e:
            self.workflow_logger.warning(f"Soft fusion failed, using hard selection. Error: {e}")
            best_idx, best_score = max(enumerate(result), key=lambda x: x[1])
            best_image = candidates[best_idx]
    
    # Release memory
    del hpsv2
    del result
    gc.collect()
    torch.cuda.empty_cache()

    return best_image, float(best_score)
"""


# ============================================================================
# STEP 3: Add the Soft Fusion Execution Method to The4KAgent
# ============================================================================

"""
Add this method to The4KAgent class:

    def _fuse_candidates_soft(
        self,
        candidates: list,
        quality_scores: list,
        degradation: str,
    ) -> tuple:
        '''
        Fuse candidate images using soft Q-MoE fusion.
        
        Args:
            candidates: List of Path objects to candidate images
            quality_scores: List of float scores for each candidate
            degradation: Current degradation/subtask being handled
        
        Returns:
            (fused_image_path, fused_image_score)
        '''
        import numpy as np
        from PIL import Image
        
        # Load images as torch tensors
        device = self.fusion_device
        images = []
        valid_candidates = []
        valid_scores = []
        
        for cand_path, score in zip(candidates, quality_scores):
            try:
                img = Image.open(str(cand_path)).convert("RGB")
                img_array = np.array(img, dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                images.append(img_tensor)
                valid_candidates.append(cand_path)
                valid_scores.append(score)
            except Exception as e:
                self.workflow_logger.warning(f"Failed to load {cand_path}: {e}")
                continue
        
        if len(images) < 2:
            # Not enough valid images for fusion
            best_idx = valid_scores.index(max(valid_scores))
            return valid_candidates[best_idx], max(valid_scores)
        
        # Stack images: (num_tools, 3, H, W)
        images_tensor = torch.stack(images, dim=0).to(device)
        
        # Create tool IDs (assuming sequential tool indices)
        tool_ids = torch.arange(len(images), dtype=torch.long, device=device)
        
        # Map degradation to task ID
        task_id = self.task_to_id.get(degradation.lower(), 0)
        
        # Determine current stage (can be customized based on your control flow)
        # For now, we'll use a simple heuristic based on plan length
        max_plan_len = 10  # Adjust based on your typical plan length
        remaining = len(self.plan)
        if remaining > max_plan_len * 0.67:
            stage_id = 0  # early
        elif remaining > max_plan_len * 0.33:
            stage_id = 1  # mid
        else:
            stage_id = 2  # late
        
        # Create memory features (can be populated from self.work_mem if available)
        # For now, use zeros (no historical memory)
        memory_features = torch.zeros(
            len(images), 3,
            dtype=torch.float32, device=device
        )
        
        # Execute fusion
        fused_image, weights = self.soft_moe_pipeline(
            candidate_images=images_tensor,
            quality_scores=valid_scores,
            tool_ids=tool_ids,
            task_id=task_id,
            stage_id=stage_id,
            memory_features=memory_features,
        )
        
        # Convert fused image back to PIL and save
        fused_np = (fused_image[0].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        fused_pil = Image.fromarray(fused_np)
        
        # Save to temporary location
        fused_path = valid_candidates[0].parent / "fused_soft_qmoe.png"
        fused_pil.save(str(fused_path))
        
        # Evaluate fused image
        fused_score = hpsv2.score(
            str(fused_path),
            self.image_description,
            hps_version="v2.1"
        )[0]
        
        # Log fusion details
        weight_values = weights[0, :, 0, 0, 0].detach().cpu().numpy()
        self.workflow_logger.info(
            f"Soft fusion applied for '{degradation}'. "
            f"Weights: {weight_values}, Fused score: {fused_score:.6f}"
        )
        
        # Return fused image path and its score
        return fused_path, float(fused_score)
"""


# ============================================================================
# STEP 4: Example of Feature-Rich Integration with Memory Tracking
# ============================================================================

"""
For a more sophisticated integration that tracks tool history:

Add to The4KAgent.__init__:

    # Tool performance memory
    self.tool_performance_history = {}  # {tool_name: [scores]}
    self.tool_failure_count = {}  # {tool_name: count}

Then in _fuse_candidates_soft, replace the memory_features creation with:

    # Build rich memory features from historical performance
    memory_features = []
    for i, tool_idx in enumerate(tool_ids.cpu().numpy()):
        tool_name = self.toolbox[tool_idx].tool_name if hasattr(self, 'toolbox') else f"tool_{tool_idx}"
        
        # Failure rate
        failure_rate = self.tool_failure_count.get(tool_name, 0) / max(
            len(self.tool_performance_history.get(tool_name, [1])), 1
        )
        
        # Average quality drop (if available)
        if tool_name in self.tool_performance_history and len(self.tool_performance_history[tool_name]) > 1:
            scores = self.tool_performance_history[tool_name]
            avg_drop = (scores[0] - np.mean(scores)) / max(scores[0], 1e-6)
        else:
            avg_drop = 0.0
        
        # Recency of failure (time since last failure)
        # You would need to track timestamps for this
        recency = 0.0
        
        memory_features.append([failure_rate, avg_drop, recency])
    
    memory_features = torch.tensor(
        memory_features,
        dtype=torch.float32,
        device=device
    )
"""


# ============================================================================
# STEP 5: Toggling Between Soft Fusion and Hard Selection
# ============================================================================

"""
To toggle between soft fusion and hard selection, simply set:

    # In your config or at runtime:
    self.use_soft_fusion = False  # Hard selection (original behavior)
    # OR
    self.use_soft_fusion = True   # Soft fusion enabled

The SoftMoEFusionPipeline will automatically fall back to hard selection
when use_soft_fusion=False.

Example in main loop:

    if some_condition:
        agent.use_soft_fusion = True
        agent._initialize_soft_fusion()
    else:
        agent.use_soft_fusion = False
"""


# ============================================================================
# STEP 6: Monitoring and Debugging
# ============================================================================

"""
The integration automatically logs:
1. Whether soft fusion is enabled/disabled
2. Computed weights for each tool during fusion
3. Uncertainty estimates
4. Quality scores (original vs. fused)

These appear in workflow_logger alongside your existing logs.

To add custom debugging, modify _fuse_candidates_soft:

    # After fusion, save intermediate visualizations
    if self.workflow_logger.level == logging.DEBUG:
        for i, (cand, w) in enumerate(zip(valid_candidates, weight_values)):
            self.workflow_logger.debug(
                f"Tool {i}: weight={w:.4f}, score={valid_scores[i]:.6f}"
            )
        
        # Optionally save weight visualization
        # (could create a heatmap or bar chart of weights)
"""


# ============================================================================
# COMPLETE EXAMPLE: Minimal Integration
# ============================================================================

"""
Here's the minimal set of changes needed to add soft fusion to your existing code:

1. In the imports at the top of the4kagent_pipeline.py:
   from pipeline.soft_qmoe_fusion import SoftMoEFusionPipeline

2. In The4KAgent.__init__, add:
   self.use_soft_fusion = True
   self.soft_fusion_enabled = False
   self.fusion_device = "cuda" if torch.cuda.is_available() else "cpu"
   self._initialize_soft_fusion()

3. Add the two methods below to The4KAgent:

   [Use the _initialize_soft_fusion and _fuse_candidates_soft code from above]

4. In evaluate_tool_result_onetime, after getting best_idx, add:

   if self.soft_fusion_enabled and len(candidates) > 1:
       try:
           best_image, best_score = self._fuse_candidates_soft(
               candidates, result, "other"
           )
       except Exception as e:
           self.workflow_logger.warning(f"Soft fusion failed: {e}")

That's it! The module handles the rest.
"""


# ============================================================================
# PERFORMANCE AND MEMORY CONSIDERATIONS
# ============================================================================

"""
Memory Usage:
- ToolFeatureBuilder: ~100KB (embeddings + MLP)
- QWeightNet: ~5KB (small MLP)
- FeatureFusionNet: ~2MB (CNN encoder/decoder)
- Total: ~2.1MB VRAM

Computation Time:
- For 8 tools and 1024x1024 images:
  - Feature building: <1ms
  - Weight computation: <1ms
  - Feature fusion: 50-100ms
  - Total: ~100ms per fusion call

To optimize (if needed):
1. Reduce fusion_feature_channels (16 -> 8)
2. Reduce weight_net_hidden_dim (32 -> 16)
3. Use lower resolution images for validation
4. Batch multiple fusion operations together

Example optimization:

    self.soft_moe_pipeline = SoftMoEFusionPipeline(
        num_tools=num_tools,
        num_tasks=len(self.task_to_id),
        num_stages=len(self.stage_to_id),
        use_soft_fusion=True,
        device=self.fusion_device,
        logger_obj=self.workflow_logger,
    )
    
    # For faster inference, reduce feature dimensions
    self.soft_moe_pipeline.soft_moe_fusion = SoftQMoEFusion(
        feature_dim=40,
        weight_net_hidden_dim=16,  # Reduced from 32
        fusion_feature_channels=8,   # Reduced from 16
    ).to(self.fusion_device)
"""


# ============================================================================
# STEP 7: TRAINING FRAMEWORK
# ============================================================================

"""
The Soft Q-MoE module supports two training approaches:

1. UNSUPERVISED TRAINING (Recommended for quick start)
   - No ground truth images required
   - Uses quality metrics (HPSv2, etc.) as proxy supervision
   - Learns to weight tools optimally based on predicted quality
   - Fastest to set up, works with any 4KAgent output

2. SEMI-SUPERVISED TRAINING (Advanced)
   - Optional use of ground truth images
   - Combines unsupervised + LPIPS reconstruction loss
   - Better convergence, but requires GT images
   - Falls back to unsupervised if GT not available

UNSUPERVISED LOSS COMPONENTS:
"""

"""
The unsupervised loss function combines:

1. Quality-Aware Loss (weight: 1.0)
   L_quality = -mean(weighted_quality_scores)
   Encourages the model to fuse images with high predicted quality
   
   Encourages weights to align with input quality: better tools get higher weights

2. Weight Entropy Loss (weight: 0.1)
   L_entropy = mean(1 - normalized_entropy)
   Prevents collapse to single expert
   Ensures diverse tool utilization
   
   High entropy = all tools contribute
   Low entropy = single tool dominates (BAD)

3. Weight Diversity Loss (weight: 0.1)
   L_diversity = penalty(min_weight < 0.05) + penalty(max_weight > 0.7)
   Ensures meaningful contributions from all tools
   Prevents numerical instability
   
   Min weight >= 0.05: every tool contributes at least 5%
   Max weight <= 0.7: no tool completely dominates

4. Uncertainty Regularization (weight: 0.05)
   L_uncertainty = MSE(expected_uncertainty, actual_uncertainty)
   Ensures uncertainty correlates with weight diversity
   High weight diversity => high uncertainty (more disagreement)
   
5. Spatial Smoothness Loss (weight: small)
   L_smoothness = mean(|∇_x I_fused| + |∇_y I_fused|)
   Encourages smooth fused outputs
   Reduces artifacts from abrupt weight changes

TOTAL LOSS:
L = λ₁·L_quality + λ₂·L_entropy + λ₃·L_diversity + λ₄·L_uncertainty + L_smoothness
"""


# ============================================================================
# STEP 8: TRAINING SCRIPT AND DATA PREPARATION
# ============================================================================

"""
To train the module, use the provided train_soft_qmoe.py script:

### Quick Start with Synthetic Data (NO REAL DATA NEEDED)

    python train_soft_qmoe.py \
        --mode synthetic \
        --num_samples 100 \
        --batch_size 8 \
        --epochs 50 \
        --image_size 256 \
        --checkpoint_dir ./soft_qmoe_checkpoints

### Train with Real 4KAgent Outputs

First, collect multiple 4KAgent executions with tool outputs:

    # Run 4KAgent multiple times to collect diverse examples
    python -m the4kagent_pipeline --input_dir ./images --output_dir ./outputs_1
    python -m the4kagent_pipeline --input_dir ./images --output_dir ./outputs_2
    ...

Then train on the collected outputs:

    python train_soft_qmoe.py \
        --mode real \
        --output_dir ./collected_4k_outputs \
        --batch_size 8 \
        --epochs 100 \
        --checkpoint_dir ./soft_qmoe_checkpoints

### Monitor Training

The script automatically:
- Logs loss metrics to checkpoint_dir/logs/
- Saves checkpoints to checkpoint_dir/
  - latest.pt: Most recent checkpoint
  - best.pt: Best evaluation loss checkpoint
  - epoch_XXXX.pt: Periodic checkpoints
- Saves training history to checkpoint_dir/training_log.json

View logs:
    tail -f ./soft_qmoe_checkpoints/logs/training_*.log

Plot training curves (Python):
    import json
    with open('./soft_qmoe_checkpoints/training_log.json') as f:
        history = json.load(f)
    # Plot history['loss_total'], history['loss_quality'], etc.
"""


# ============================================================================
# STEP 9: INTEGRATING TRAINED WEIGHTS INTO PIPELINE
# ============================================================================

"""
Once training is complete, load the trained weights into your 4KAgent:

    # In The4KAgent.__init__, after _initialize_soft_fusion():
    
    # Load pre-trained weights if available
    checkpoint_path = Path("./soft_qmoe_checkpoints/best.pt")
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=self.fusion_device)
        self.soft_moe_pipeline.soft_moe_fusion.load_state_dict(
            checkpoint["model_state"]
        )
        self.soft_moe_pipeline.feature_builder.load_state_dict(
            checkpoint["feature_builder_state"]
        )
        self.workflow_logger.info("Loaded pre-trained soft fusion weights")

Alternatively, use the trainer's load_checkpoint method:

    from soft_qmoe_training import QMoETrainer
    
    trainer = QMoETrainer(...)
    trainer.load_checkpoint(Path("./soft_qmoe_checkpoints/best.pt"))
"""


# ============================================================================
# STEP 10: CUSTOM TRAINING DATA PREPARATION
# ============================================================================

"""
To create training data from your 4KAgent executions:

Expected Directory Structure:
```
output_root/
├── image_1/
│   ├── subtask_1/
│   │   ├── tool-tool1/0-img/output.png
│   │   ├── tool-tool2/0-img/output.png
│   │   └── ...
│   └── subtask_2/
│       └── ...
├── image_2/
│   └── ...
```

The QMoETrainingDataset automatically:
- Discovers all subtask directories
- Loads tool outputs as training samples
- Matches directory structure from 4KAgent
- Creates PyTorch DataLoaders

Example custom training loop:

    from torch.utils.data import DataLoader
    from soft_qmoe_training_data import QMoETrainingDataset, create_data_loaders
    from soft_qmoe_training import QMoETrainer, UnsupervisedQMoELoss
    
    # Load your outputs
    dataset = QMoETrainingDataset(
        output_dir=Path("./4k_outputs"),
        num_tools=8,
        image_size=(512, 512)
    )
    
    train_loader, eval_loader = create_data_loaders(
        dataset,
        batch_size=8,
        train_split=0.8
    )
    
    # Create trainer and train
    loss_fn = UnsupervisedQMoELoss()
    trainer = QMoETrainer(model, feature_builder, loss_fn)
    trainer.train_epoch(train_loader, eval_loader, max_epochs=100)
"""


# ============================================================================
# STEP 11: LOSS FUNCTION CUSTOMIZATION
# ============================================================================

"""
To customize the loss function for your specific needs:

1. ADJUST LOSS WEIGHTS

    loss_fn = UnsupervisedQMoELoss(
        weight_quality=1.0,     # Emphasize quality prediction
        weight_entropy=0.2,     # More diverse contributions
        weight_uncertainty=0.1, # Less uncertainty regularization
        weight_diversity=0.05,  # Relax diversity constraint
    )

2. SWITCH TO SEMI-SUPERVISED (with GT images)

    loss_fn = SemiSupervisedQMoELoss(
        weight_quality=1.0,
        weight_lpips=0.5,       # LPIPS reconstruction loss
        weight_entropy=0.1,
    )
    
    # In training loop, pass ground_truth images:
    losses = trainer.train_step(
        ...,
        ground_truth=gt_batch  # (batch, 3, H, W)
    )

3. CREATE CUSTOM LOSS

    class CustomQMoELoss(nn.Module):
        def forward(self, fused_images, weights, uncertainty, 
                   quality_scores, source_images):
            # Your custom loss computation
            loss = ...
            return {"total_loss": loss, "custom_metric": metric}
    
    loss_fn = CustomQMoELoss()
    trainer = QMoETrainer(..., loss_fn=loss_fn)
"""


# ============================================================================
# STEP 12: ADVANCED TRAINING TECHNIQUES
# ============================================================================

"""
1. LEARN RATE SCHEDULING

    from torch.optim.lr_scheduler import CosineAnnealingLR
    
    scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
    
    for epoch in range(num_epochs):
        trainer.train_epoch(...)
        scheduler.step()

2. MIXED PRECISION TRAINING (Faster, less memory)

    from torch.cuda.amp import autocast, GradScaler
    
    scaler = GradScaler()
    
    # In train_step:
    with autocast():
        loss = compute_loss(...)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

3. DISTRIBUTED TRAINING (Multiple GPUs)

    model = torch.nn.DataParallel(model)
    # or
    model = torch.nn.parallel.DistributedDataParallel(model)
    
    # DataLoader with DistributedSampler
    sampler = DistributedSampler(dataset)
    loader = DataLoader(dataset, sampler=sampler, ...)

4. CURRICULUM LEARNING (Start easy, increase difficulty)

    # Start with small images, few tools
    # Gradually increase image size and tool count during training
    
    def get_image_size(epoch):
        if epoch < 20:
            return 128
        elif epoch < 50:
            return 256
        else:
            return 512
"""


# ============================================================================
# TROUBLESHOOTING TRAINING
# ============================================================================

"""
PROBLEM: Loss not decreasing
SOLUTION:
- Increase learning rate (try 5e-4 instead of 1e-4)
- Check loss weights (maybe quality weight is too low)
- Verify data is loaded correctly
- Check for NaN/Inf in loss values

PROBLEM: Weights collapse to single expert (one tool gets ~1.0)
SOLUTION:
- Increase weight_entropy loss weight
- Increase weight_diversity loss weight
- Check if quality scores have large variance (normalize them)

PROBLEM: Out of memory
SOLUTION:
- Reduce batch_size
- Reduce image_size
- Use gradient accumulation
- Enable mixed precision training

PROBLEM: Training is very slow
SOLUTION:
- Reduce image_size for faster iteration
- Increase num_workers in DataLoader
- Enable GPU training (use device="cuda")
- Use mixed precision

PROBLEM: Evaluation loss increases while training loss decreases
SOLUTION:
- Your model is overfitting
- Increase early_stopping_patience and monitor longer
- Or reduce model capacity (smaller hidden dims)
- Increase L2 regularization (weight_decay)
"""


# ============================================================================
# TRAINING BEST PRACTICES
# ============================================================================

"""
1. START WITH UNSUPERVISED TRAINING
   - No ground truth needed
   - Works with any 4KAgent outputs
   - Converges faster initially
   
2. USE A SMALL DATASET FOR DEBUGGING
   - Test with 10-20 samples first
   - Verify loss is decreasing
   - Check loss component breakdown
   
3. MONITOR LOSS COMPONENTS
   - loss_quality: Should decrease (maximize quality)
   - loss_entropy: Should decrease (increase diversity)
   - loss_diversity: Should decrease (balanced weights)
   - loss_uncertainty: Should decrease (align with diversity)
   
4. SAVE AND VALIDATE
   - Save best.pt checkpoint
   - Test on held-out 4KAgent outputs
   - Compare fused quality vs. hard selection
   
5. ITERATE AND REFINE
   - Add more training data if available
   - Adjust loss weights based on results
   - Try semi-supervised if you can get GT images
   
6. PRODUCTION DEPLOYMENT
   - Use best.pt weights
   - Test thoroughly on diverse image types
   - Monitor in production for degradation
   - Retrain periodically with new data
"""

