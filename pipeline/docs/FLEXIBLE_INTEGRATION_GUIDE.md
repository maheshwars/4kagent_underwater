"""
INTEGRATION GUIDE: Flexible Soft Q-MoE with Dynamic Tool Handling

This guide explains how to integrate the NEW flexible architecture that handles
variable tool counts per task using the tool registry.

KEY CHANGES FROM ORIGINAL:
1. Tool Registry: Global mapping of tools to IDs
2. Task-Specific Tool Filtering: Automatically selects tools for each degradation
3. Variable Weights: Weight network outputs correct-sized weights per task
4. Flexible Feature Building: Works with 3-9 tools per task

MIGRATION PATH:
- Old: soft_qmoe_fusion.py (original, fixed 8-tool design)
- New: soft_qmoe_fusion_flexible.py (supports variable tools)
        tool_registry.py (global tool ID scheme)
- Compatible: Old integration steps still work, just use flexible module

START HERE: Steps 1-2 for new projects, Steps 3-5 for migrating existing code
"""


# ============================================================================
# STEP 1: UNDERSTAND THE TOOL REGISTRY
# ============================================================================

"""
The tool registry provides a global ID scheme for all tools:

    from pipeline.tool_registry import get_tool_registry
    
    registry = get_tool_registry()
    print(registry.summary())  # See all tools and task mappings
    
    # Query the registry
    brightening_tools = registry.get_task_tool_ids("brightening")  # [0, 1, 2, 3, 4]
    tool_name = registry.get_tool_name(3)  # "MAXIM_brightening"
    num_tools_globally = registry.get_num_tools()  # Total unique tools
    num_tools_for_task = registry.get_num_tools("denoising")  # 6 for denoising

Key design:
- Each unique tool gets a GLOBAL ID (0-N where N = total unique tools)
- Tool IDs remain consistent across all tasks
- Task queries return the relevant tool IDs for that degradation
- This is defined in tool_registry.py's get_tasks_tools_mapping()

To add/modify tools:
1. Edit get_tasks_tools_mapping() in tool_registry.py
2. The registry automatically recomputes on next import
3. Global tool IDs will shift (tools are sorted alphabetically)
4. Integration code continues to work unchanged!
"""


# ============================================================================
# STEP 2A: INITIALIZE FLEXIBLE FUSION IN THE4KAGENT (FOR NEW PROJECTS)
# ============================================================================

"""
In your The4KAgent.__init__:

    import torch
    from pipeline.soft_qmoe_fusion_flexible import FlexibleSoftMoEFusionPipeline
    from pipeline.tool_registry import get_tool_registry, get_num_tools
    
    # Get registry
    self.tool_registry = get_tool_registry()
    
    # Soft fusion setup (same as before)
    self.use_soft_fusion = True
    self.soft_fusion_enabled = False
    self.fusion_device = "cuda" if torch.cuda.is_available() else "cpu"
    
    self._initialize_soft_fusion_flexible()

Add this method:

    def _initialize_soft_fusion_flexible(self):
        '''Initialize flexible soft Q-MoE fusion.'''
        if not self.use_soft_fusion:
            self.workflow_logger.info("Soft fusion disabled.")
            return
        
        try:
            # Get registry once
            registry = self.tool_registry
            global_num_tools = registry.get_num_tools()  # Total unique tools
            num_degradations = len(registry.get_tasks())  # Number of tasks
            num_stages = 3  # Early, Mid, Late
            
            # Initialize pipeline
            self.soft_moe_pipeline = FlexibleSoftMoEFusionPipeline(
                global_num_tools=global_num_tools,  # e.g., 33
                num_tasks=num_degradations,           # e.g., 8
                num_stages=num_stages,
                use_soft_fusion=True,
                device=self.fusion_device,
                logger_obj=self.workflow_logger,
            )
            
            # Eval mode for inference
            self.soft_moe_pipeline.eval()
            
            self.soft_fusion_enabled = True
            self.workflow_logger.info(
                f"Soft fusion initialized: {global_num_tools} global tools, "
                f"{num_degradations} tasks"
            )
            
        except Exception as e:
            self.workflow_logger.warning(f"Failed to initialize soft fusion: {e}")
            self.soft_fusion_enabled = False
"""


# ============================================================================
# STEP 2B: MIGRATE FROM ORIGINAL TO FLEXIBLE (FOR EXISTING CODE)
# ============================================================================

"""
If you're using the original soft_qmoe_fusion.py:

1. OLD CODE:
   from pipeline.soft_qmoe_fusion import SoftMoEFusionPipeline
   
   pipeline = SoftMoEFusionPipeline(
       num_tools=8,  # Fixed 8 tools
       num_tasks=8,
       ...
   )

2. NEW CODE (Flexible):
   from pipeline.soft_qmoe_fusion_flexible import FlexibleSoftMoEFusionPipeline
   from pipeline.tool_registry import get_tool_registry
   
   registry = get_tool_registry()
   pipeline = FlexibleSoftMoEFusionPipeline(
       global_num_tools=registry.get_num_tools(),  # Auto-compute
       num_tasks=len(registry.get_tasks()),
       ...
   )

3. DIFFERENCE IN USAGE:
   Instead of:
       self.soft_moe_pipeline(
           candidate_images=images,
           quality_scores=result,
           tool_ids=tool_ids,  # 0-7 (local)
           task_id=task_id,
       )
   
   Do:
       tool_ids_global = get_task_tool_ids(current_task)  # [0, 2, 5, ...] (global)
       tool_ids_tensor = torch.tensor([tool_ids_global] * batch_size)
       
       self.soft_moe_pipeline(
           candidate_images=images,
           quality_scores=result,
           tool_ids=tool_ids_tensor,  # Global IDs
           task_id=task_id_global,
       )

Benefits:
- Automatic tool count per task
- Consistent tool embeddings across tasks
- No hardcoded tool IDs in integration code
- Easy to add/remove tools without changing integration
"""


# ============================================================================
# STEP 3: CONVERT TASK NAME TO TASK ID
# ============================================================================

"""
In evaluate_tool_result_onetime, you need to map current degradation to task ID:

    from pipeline.tool_registry import get_tool_registry
    
    def get_task_id_from_name(self, task_name: str) -> int:
        '''Convert task name (degradation) to its ID in the registry.'''
        registry = self.tool_registry
        tasks = registry.get_tasks()  # ['brightening', 'defocus deblurring', ...]
        
        for task_id, registered_task in enumerate(tasks):
            if registered_task.lower() == task_name.lower():
                return task_id
        
        raise ValueError(f"Task '{task_name}' not in registry")
    
    # Usage:
    current_task = "denoising"  # Your current task
    task_id = self.get_task_id_from_name(current_task)  # Returns 3 (or whatever)
"""


# ============================================================================
# STEP 4: UPDATED FUSION EXECUTION METHOD
# ============================================================================

"""
Update your _fuse_candidates_soft method to use flexible architecture:

    def _fuse_candidates_soft(
        self,
        candidates: list,
        quality_scores: list,
        degradation: str,
    ) -> tuple:
        '''Fuse candidates using flexible soft Q-MoE.'''
        import numpy as np
        from PIL import Image
        import torch
        from pipeline.tool_registry import get_task_tool_ids, get_tool_registry
        
        # Get task ID
        registry = self.tool_registry
        tasks = registry.get_tasks()
        task_id = None
        for tid, task_name in enumerate(tasks):
            if task_name.lower() == degradation.lower():
                task_id = tid
                break
        
        if task_id is None:
            self.workflow_logger.warning(f"Task '{degradation}' not found")
            # Fallback to hard selection
            best_idx = quality_scores.index(max(quality_scores))
            return candidates[best_idx], max(quality_scores)
        
        # Get tools for this task (GLOBAL tool IDs)
        task_tool_ids_global = get_task_tool_ids(degradation)
        num_tools_for_task = len(task_tool_ids_global)
        
        # Load images
        device = self.fusion_device
        images = []
        valid_candidates = []
        valid_scores = []
        
        for cand_path, score in zip(candidates[:num_tools_for_task], 
                                    quality_scores[:num_tools_for_task]):
            try:
                img = Image.open(str(cand_path)).convert("RGB")
                img_array = np.array(img, dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
                images.append(img_tensor)
                valid_candidates.append(cand_path)
                valid_scores.append(score)
            except Exception as e:
                self.workflow_logger.warning(f"Failed to load {cand_path}: {e}")
        
        if len(images) < 2:
            # Not enough images for fusion
            best_idx = valid_scores.index(max(valid_scores))
            return valid_candidates[best_idx], max(valid_scores)
        
        # Stack images: (batch=1, num_tools, 3, H, W)
        images_tensor = torch.stack(images, dim=0).unsqueeze(0).to(device)
        
        # Create global tool IDs tensor: (batch, num_tools)
        tool_ids_tensor = torch.tensor(
            [task_tool_ids_global],  # Same global IDs for all batches
            dtype=torch.long,
            device=device
        )
        
        # Determine stage
        remaining = len(self.plan)
        max_plan_len = 10
        if remaining > max_plan_len * 0.67:
            stage_id = 0  # early
        elif remaining > max_plan_len * 0.33:
            stage_id = 1  # mid
        else:
            stage_id = 2  # late
        
        # Memory features (optional)
        memory_features = torch.zeros(
            images_tensor.shape[0], len(images), 3,
            dtype=torch.float32, device=device
        )
        
        # Execute fusion
        try:
            fused_image, weights, metadata = self.soft_moe_pipeline(
                candidate_images=images_tensor,
                quality_scores=valid_scores,  # List of floats
                tool_ids=tool_ids_tensor,      # Global IDs
                task_id=task_id,
                stage_id=stage_id,
                memory_features=memory_features,
            )
        except Exception as e:
            self.workflow_logger.warning(f"Fusion failed: {e}. Using hard selection.")
            best_idx = valid_scores.index(max(valid_scores))
            return valid_candidates[best_idx], max(valid_scores)
        
        # Convert back to PIL and save
        fused_np = (fused_image[0].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        fused_pil = Image.fromarray(fused_np)
        
        fused_path = valid_candidates[0].parent / "fused_soft_qmoe.png"
        fused_pil.save(str(fused_path))
        
        # Evaluate
        fused_score = hpsv2.score(
            str(fused_path),
            self.image_description,
            hps_version="v2.1"
        )[0]
        
        # Log
        if metadata["method"] == "soft_fusion":
            weights_list = metadata["weights"]
            self.workflow_logger.info(
                f"Soft fusion for '{degradation}' (task_id={task_id}). "
                f"Tools: {task_tool_ids_global}. "
                f"Weights: {[f'{w:.3f}' for w in weights_list]}. "
                f"Fused score: {fused_score:.6f}"
            )
        
        return fused_path, float(fused_score)
"""


# ============================================================================
# STEP 5: TRAINING WITH FLEXIBLE ARCHITECTURE
# ============================================================================

"""
The training code (soft_qmoe_training.py) works with flexible architecture.

Key changes for training:
1. Construct features with GLOBAL tool IDs
2. Use tool_registry to map tools to global IDs
3. Training automatically handles variable tool counts

Example training data preparation:

    from soft_qmoe_training_data import QMoETrainingDataset
    from tool_registry import get_tool_registry, get_task_tool_ids
    
    # Load dataset
    dataset = QMoETrainingDataset(
        output_dir=Path("./4k_outputs"),
        num_tools=get_tool_registry().get_num_tools(),  # Global count
        image_size=(512, 512)
    )
    
    # In dataset, when loading a sample for a specific task:
    task = "denoising"
    task_tool_ids_global = get_task_tool_ids(task)
    
    # Load only the tools for this task
    images = [load_tool_output(i) for i in task_tool_ids_global]
    
    # Training loop handles the rest
"""


# ============================================================================
# STEP 6: UNDERSTANDING THE GLOBAL TOOL ID MAPPING
# ============================================================================

"""
Example Registry State (simplified):

Tool Registry (Global ID Scheme):
┌─────────┬────────────────────────┬──────────────────────────────────────┐
│ ID      │ Tool Name              │ Used in Tasks                        │
├─────────┼────────────────────────┼──────────────────────────────────────┤
│ 0       │ ConstantShift          │ brightening                          │
│ 1       │ DiffBIR                │ super-resolution                     │
│ 2       │ DiffPlugin_brightening │ brightening                          │
│ 3       │ DiffPlugin_defocus     │ defocus deblurring                   │
│ ... etc ...                                                              │
│ 10      │ MAXIM_brightening      │ brightening                          │
│ 11      │ MAXIM_dehazing         │ dehazing                             │
│ ... etc ...                                                              │
└─────────┴────────────────────────┴──────────────────────────────────────┘

Task-to-Tools Mapping (uses Global IDs):
- brightening (task_id=0): [0, 2, 10, ...]      ← global IDs
- denoising (task_id=3): [5, 7, 11, 15, 18, ...]  ← global IDs (6 tools)
- super-resolution (task_id=7): [1, 8, 12, ...]  ← global IDs

Benefits:
1. Tool embeddings use global IDs → consistent across tasks
2. Tools can appear in multiple tasks → same embedding used
3. Variable tool counts handled automatically
4. Easy to add new tools or modify task assignments

When you train:
1. Feature builder learns embeddings for global_num_tools (e.g., 33)
2. Weight network outputs weights for task-specific tools
3. At inference, you extract tool_ids_for_task and use those
"""


# ============================================================================
# STEP 7: HANDLING MULTIPLE TOOLS WITH SAME NAME (e.g., SwinIR variants)
# ============================================================================

"""
Problem: You have SwinIR with different pretrained_on values

Solution: Treat each variant as a SEPARATE tool in registry

Example in get_tasks_tools_mapping():

    "denoising": [
        ...,
        "SwinIR_denoise15",  # Global ID: 20
        "SwinIR_denoise50",  # Global ID: 21
        ...
    ],
    
    "super-resolution": [
        ...,
        "SwinIR_gan",        # Global ID: 22
        "SwinIR_psnr",       # Global ID: 23
        ...
    ]

This means:
- Each SwinIR variant has its own embedding
- Can learn different representations for each variant
- Correctly reflects that they're different models
- Embeddings capture task-specific tuning (denoise vs. SR)

Alternative (if variants should share embedding):
    Only list "SwinIR" once in registry
    But then in your executor, you need to make it configurable
    which variant to use based on the task
"""


# ============================================================================
# STEP 8: MONITORING AND DEBUGGING
# ============================================================================

"""
With flexible architecture, debug information is richer:

    metadata from fusion call contains:
    - method: "soft_fusion" or "hard_selection"
    - weights: List of weights for actual tools in this task
    - (can be extended with uncertainty, etc.)

Example logging:

    fused, weights, metadata = self.soft_moe_pipeline(...)
    
    if metadata["method"] == "soft_fusion":
        print(f"Soft fusion applied")
        print(f"Weights: {metadata['weights']}")  # [0.3, 0.5, 0.2] (for 3 tools)
        print(f"Selected tools: {task_tool_ids_global}")
    
    # Compare with hard selection
    best_idx = quality_scores.index(max(quality_scores))
    print(f"Hard selection would pick tool {best_idx}")

Add this to _fuse_candidates_soft for detailed logging:

    self.workflow_logger.debug(
        f"Fusion debug - Task: {degradation} (ID={task_id}), "
        f"Tools: {task_tool_ids_global} (count={len(task_tool_ids_global)}), "
        f"Method: {metadata['method']}"
    )
"""


# ============================================================================
# STEP 9: EXTENDING WITH NEW TOOLS OR TASKS
# ============================================================================

"""
To add a NEW tool or modify existing mappings:

1. Edit tool_registry.py, update get_tasks_tools_mapping():

    "brightening": [
        "HistogramEqualization",
        "GammaCorrection",
        "ConstantShift",
        "MAXIM_brightening",
        "DiffPlugin_brightening",
        "NewBrighteningTool",  ← Add here
    ]

2. That's it! Next import automatically recomputes:
   - New global tool ID assigned to NewBrighteningTool
   - All existing integration code continues to work
   - Feature builder learns embedding for new tool
   - Training automatically includes new tool

3. In the executor, implement NewBrighteningTool class
   and register it in your tool dispatcher

The registry handles everything else!
"""


# ============================================================================
# STEP 10: COMPARING FLEXIBLE VS. ORIGINAL ARCHITECTURE
# ============================================================================

"""
Original (soft_qmoe_fusion.py):
✓ Simpler code (fixed num_tools=8)
✓ Good for learning/prototyping
✗ Wastes capacity for small tool sets
✗ Fixed tool order (0-7)
✗ Hard to adapt if tool count changes
✗ Padding/masking complexity

Flexible (soft_qmoe_fusion_flexible.py):
✓ Handles real tool structure (3-9 tools per task)
✓ Global tool registry (extensible)
✓ Variable-length weight vectors
✓ Efficient (no wasted capacity)
✓ Tool-specific embeddings across tasks
✓ Easy to add/remove tools
✓ Production ready

Recommendation:
- Use FLEXIBLE for any real 4KAgent integration
- Use ORIGINAL for research/understanding
- Both can coexist in codebase
"""


# ============================================================================
# COMPLETE EXAMPLE: MINIMAL FLEXIBLE INTEGRATION
# ============================================================================

"""
Minimal code needed to add flexible fusion:

1) In imports:
    from pipeline.soft_qmoe_fusion_flexible import FlexibleSoftMoEFusionPipeline
    from pipeline.tool_registry import get_tool_registry, get_task_tool_ids

2) In __init__:
    self.tool_registry = get_tool_registry()
    registry = self.tool_registry
    self.soft_moe_pipeline = FlexibleSoftMoEFusionPipeline(
        global_num_tools=registry.get_num_tools(),
        num_tasks=len(registry.get_tasks()),
        num_stages=3,
    )

3) In fusion method:
    task_id = 3  # Or computed from degradation
    task_tool_ids = get_task_tool_ids(current_task)
    
    fused, weights, _ = self.soft_moe_pipeline(
        candidate_images=images,
        quality_scores=scores,
        tool_ids=torch.tensor([task_tool_ids] * batch),
        task_id=task_id,
        stage_id=stage_id,
    )

That's it!
"""
