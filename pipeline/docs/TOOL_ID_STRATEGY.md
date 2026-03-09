"""
STRATEGIC RECOMMENDATION: How to Handle Tools and Tool IDs

This document answers your core question:
"How do you suggest we handle the num_tools and assigning tools_id to the tools 
which then will be used for embeddings and then tool features?"

ANSWER: Use the Flexible Architecture with Global Tool Registry
"""


# ============================================================================
# EXECUTIVE SUMMARY
# ============================================================================

"""
YOUR SITUATION:
  • 8 different degradations (tasks)
  • Each degradation has different tools (3-9 per task)
  • Some tools appear in multiple degradations
  • Tool set will evolve over time (you said "might be adjustments later")

THE SOLUTION:
  ✓ Global Tool Registry: Central mapping of all tools to unique IDs
  ✓ Flexible Architecture: Variable tool counts per task
  ✓ Consistent Embeddings: Same tool ID → same embedding across all tasks

WHY THIS WORKS:
  • Aligns with your real 4KAgent structure
  • Efficient: compute only for actual tools per task
  • Extensible: Easy to modify tools without breaking code
  • Trainable: Each tool learns meaningful representation
  • Maintainable: Clear tool tracking and monitoring


WHAT YOU GET:
  1. tool_registry.py (created) - Central tool authority
  2. soft_qmoe_fusion_flexible.py (created) - Variable-tool fusion
  3. FLEXIBLE_INTEGRATION_GUIDE.md (created) - Implementation guide
  4. ARCHITECTURE_COMPARISON.md (created) - Design rationale
  
Total: 4 new files providing complete flexible infrastructure
"""


# ============================================================================
# YOUR SPECIFIC TOOL STRUCTURE
# ============================================================================

"""
Let's analyze your actual tools:

BRIGHTENING (5 tools):
  - HistogramEqualization
  - GammaCorrection
  - ConstantShift
  - MAXIM(subtask="brightening")
  - DiffPlugin(subtask="brightening")

DEFOCUS DEBLURRING (5 tools):
  - DRBNet()
  - IFAN()
  - Restormer(subtask="defocus")
  - DiffPlugin(subtask="defocus")
  - LaKDNet()

DEHAZING (4 tools):
  - XRestormer(subtask="dehazing")
  - DehazeFormer()
  - MAXIM(subtask="dehazing")
  - DiffPlugin(subtask="dehazing")

DENOISING (6 tools):
  - XRestormer(subtask="denoising")
  - SwinIR(subtask="*, pretrained_on='15')
  - SwinIR(subtask="*, pretrained_on='50')
  - MPRNet(subtask="denoising")
  - MAXIM(subtask="denoising")
  - Restormer(subtask="denoising")

... and 3 more (deraining, JPEG, motion blur, super-resolution)

KEY OBSERVATIONS:
  1. Variable count: 4-9 tools per task
  2. Tool sharing: MAXIM appears in 4 tasks, DiffPlugin in 4 tasks
  3. Tool variants: SwinIR with different pretraining for same task
  4. Subtask parameters: Many tools take subtask parameter


GLOBAL REGISTRY HANDLES ALL OF THIS:

Step 1: Identify unique tools (accounting for variants)
  - "MAXIM_brightening" (ID: X) ← for brightening task only
  - "MAXIM_dehazing" (ID: Y) ← for dehazing task only
  - "MAXIM_denoising" (ID: Z) ← for denoising task only
  - "DiffPlugin_brightening" (ID: A) ← brightening
  - "DiffPlugin_defocus" (ID: B) ← defocus deblurring
  - ... etc ...
  Total: ~33-35 unique tool instances

Step 2: Assign global IDs (0, 1, 2, ..., 32)
  - Each instance gets unique ID
  - Same ID across all tasks
  - Alphabetically sorted for consistency

Step 3: Task-to-tools mapping uses global IDs
  - brightening → [ID_HistEq, ID_GammaCorr, ID_ConstShift, ID_MAXIM_bright, ID_DiffPlugin_bright]
  - denoising → [ID_XRest_denoise, ID_SwinIR_15, ID_SwinIR_50, ID_MPRNet, ...]
  
Step 4: At inference, automatically select right tools
  - Input: degradation = "denoising"
  - Lookup: tool_ids_for_denoising = [global_id1, global_id2, ..., global_id6]
  - Process: Only 6 weight vectors, only 6 embeddings used


BENEFIT: Tools that appear in multiple tasks use the SAME embedding across all

Example:
  MAXIM_brightening has global ID 15
  MAXIM_dehazing has global ID 23
  MAXIM_denoising has global ID 31
  
  Different global IDs = different embeddings
  This is CORRECT because:
    - Different subtask parameters
    - Different training data
    - Different quality metrics
    - Should be treated as distinct models
    
  But if you want to share embeddings:
    - Just give them same global ID (doesn't make sense here)
    - Or use a different architecture
"""


# ============================================================================
# RECOMMENDED APPROACH: STEP BY STEP
# ============================================================================

"""
PHASE 1: SETUP (30 minutes)
─────────────────────────────────────────────────────────────────────────────

1.1 Understand Tool Registry
    - Read: ARCHITECTURE_COMPARISON.md (understand the concept)
    - Time: 10 minutes
    - Outcome: Understand why global IDs make sense

1.2 Review tool_registry.py
    - File: tool_registry.py (already created)
    - Look at: get_tasks_tools_mapping() function
    - Check: Does it match your actual tools?
    - Time: 10 minutes
    - Action: If tools differ, update get_tasks_tools_mapping()

1.3 Test the registry
    - Run: python pipeline/tool_registry.py
    - Output: Summary of tools and tasks
    - Verify: Correct number of tools per task
    - Time: 5 minutes


PHASE 2: UNDERSTAND FLEXIBLE ARCHITECTURE (30 minutes)
─────────────────────────────────────────────────────────────────────────────

2.1 Read architecture comparison
    - File: ARCHITECTURE_COMPARISON.md
    - Focus: Why flexible is better for your case
    - Time: 15 minutes

2.2 Review FlexibleSoftQMoEFusion code
    - File: soft_qmoe_fusion_flexible.py
    - Read: Class docstrings and comments
    - Time: 15 minutes

2.3 Ask: "Do I understand how tool_ids flow through the system?"
    - Input: tool_ids = [5, 7, 9, 11, 18, 20] (for denoising)
    - Processing: FlexibleToolFeatureBuilder uses these to index embeddings
    - Output: Weights for exactly these 6 tools
    - If yes, proceed. If no, reread FlexibleSoftQMoEFusion class


PHASE 3: INTEGRATION (1-2 hours)
─────────────────────────────────────────────────────────────────────────────

3.1 Follow FLEXIBLE_INTEGRATION_GUIDE.md Steps 1-2
    - Initialize the registry in your The4KAgent
    - Initialize FlexibleSoftMoEFusionPipeline
    - Time: 15 minutes

3.2 Follow FLEXIBLE_INTEGRATION_GUIDE.md Steps 3-4
    - Create task ID converter
    - Update _fuse_candidates_soft() method
    - Time: 30-45 minutes

3.3 Test integration
    - Load a test image
    - Call soft fusion for one degradation  
    - Check weights are correct size
    - Time: 15 minutes


PHASE 4: TRAINING (2-4 hours)
─────────────────────────────────────────────────────────────────────────────

4.1 Prepare training data
    - Synthetic: Quick test (already works)
    - Real: Collect 4KAgent outputs
    - Time: 30 min to 4 hours depending on data availability

4.2 Train model
    - Quick test: python train_soft_qmoe.py --mode synthetic --epochs 5
    - Real training: --mode real --data_dir ./outputs --epochs 100
    - Time: 10 min (synthetic) to 4 hours (real)

4.3 Validate
    - Compare fused vs. hard selection
    - Check weight distribution across tasks
    - Time: 20 minutes


TOTAL TIME: 4-8 hours to production-ready (depends on training)
"""


# ============================================================================
# DETAILED ANSWER TO YOUR QUESTION
# ============================================================================

"""
QUESTION: "How do you suggest we handle the num_tools and assigning tools_id 
to the tools which then will be used for embeddings and then tool features?"

ANSWER:

1. NUM_TOOLS HANDLING
   ────────────────────────────────────────────────────────────────────────

   DON'T use a fixed num_tools=8
   DO use variable num_tools per task:
   
   Old (WRONG for your case):
     pipeline = SoftMoEFusionPipeline(num_tools=8, ...)
     # Wastes capacity and doesn't match reality
   
   New (CORRECT for your case):
     registry = get_tool_registry()
     num_tools_globally = registry.get_num_tools()  # 33
     num_tools_for_task = registry.get_num_tools("denoising")  # 6
     
     # Initialize with global count
     pipeline = FlexibleSoftMoEFusionPipeline(
         global_num_tools=num_tools_globally,
         ...
     )
     
     # At inference, select tools for current task
     task_tools = registry.get_task_tool_ids("denoising")  # [5, 7, 9, ...]


2. TOOL ID SCHEME
   ────────────────────────────────────────────────────────────────────────

   Use a GLOBAL tool ID scheme:
   
   Structure:
     ID 0: ConstantShift
     ID 1: DiffBIR
     ID 2: DiffPlugin_brightening
     ID 3: DiffPlugin_defocus
     ... (sorted alphabetically)
     ID 32: XRestormer_sr
   
   Advantages:
     - Each tool has ONE unique ID (globally consistent)
     - Easy to add/remove tools (just update registry)
     - Tools shared across tasks use same ID (if desired)
     - Variants treated as distinct (MAXIM_bright ≠ MAXIM_hazed)
     - Extensible (add new tools without breaking code)
   
   Implementation:
     - Defined in tool_registry.get_tasks_tools_mapping()
     - Automatically computed by ToolRegistry class
     - Just add/remove strings from the task dictionaries


3. EMBEDDINGS USING TOOL IDS
   ────────────────────────────────────────────────────────────────────────

   FlexibleToolFeatureBuilder learns embeddings like this:
   
   self.tool_embeddings = nn.Embedding(global_num_tools=33, dim=16)
   
   This creates a lookup table:
     [ID 0]  → 16-dim vector (embedding for ConstantShift)
     [ID 1]  → 16-dim vector (embedding for DiffBIR)
     ...
     [ID 32] → 16-dim vector (embedding for XRestormer_sr)
   
   At forward pass:
     tool_ids = [5, 7, 9, 11, 18, 20]  (denoising tools)
     embeddings = self.tool_embeddings(tool_ids)  # (6, 16)
   
   Result: 6 embeddings, one per tool, looked up by global ID


4. TOOL FEATURES BUILDING
   ────────────────────────────────────────────────────────────────────────

   The feature vector for each tool concatenates:
   
     [Quality (5D)] + [Tool Embedding (16D)] + [Task Embedding (8D)] 
     + [Stage Embedding (8D)] + [Memory (3D)] = 40D total
   
   Example for denoising task:
     For Tool ID 5 (XRestormer_denoising):
       - quality_score = 0.7 → [embedded to 5D]
       - tool_id = 5 → look up embedding [16D]
       - task_id = 3 (denoising) → look up embedding [8D]
       - stage_id = 1 (mid) → look up embedding [8D]
       - memory = [0.02, 0.15, 0.8] [3D]
       - Result: [5D + 16D + 8D + 8D + 3D] = 40D feature vector
   
   For Tool ID 7 (SwinIR_denoise50):
       - Same process, different embeddings (because different tool ID)
       - Same task_id and stage_id
       - Different tool_id → different representation


5. COMPLETE DATA FLOW
   ────────────────────────────────────────────────────────────────────────

   Input image: [Original image]
      ↓
   Run 4KAgent, get candidates from multiple tools
      ↓
   Detect degradation type: "denoising"
      ↓
   Look up tools in registry: denoising → [5, 7, 9, 11, 18, 20]
      ↓
   Load 6 candidate images (one per tool)
      ↓
   Create tensors:
     - images: (batch, 6, 3, H, W)
     - quality_scores: [0.6, 0.7, 0.8, 0.65, 0.75, 0.72]
     - tool_ids: [5, 7, 9, 11, 18, 20]
     - task_id: 3 (denoising ID)
     - stage_id: 1 (mid)
      ↓
   FlexibleQMoE Pipeline:
     1. Build features for each of 6 tools (using their global IDs)
     2. Get weights: (batch, 6, 1, 1, 1) - only 6 weights
     3. Fuse: weighted_avg = Σ(w_i * img_i)
     4. Output: (batch, 3, H, W) fused image
      ↓
   Output: Fused image (potentially higher quality)
"""


# ============================================================================
# KEY DESIGN DECISIONS EXPLAINED
# ============================================================================

"""
DECISION 1: Tool-Task Variants (Different IDs)
──────────────────────────────────────────────

You have: MAXIM appearing in multiple tasks with different subtask parameters

Option A (What we recommend):
  MAXIM_brightening → Global ID 8
  MAXIM_dehazing → Global ID 11
  MAXIM_denoising → Global ID 19
  
  Each gets own embedding because:
    • Different subtask training
    • Different quality characteristics
    • Should be treated as distinct models
    
Option B (Alternative - share embedding):
  MAXIM → Global ID 8 (appears in all 3 tasks)
  
  But this is WRONG for you because:
    • Ignores the subtask parameter
    • Assumes same internal representation
    • Doesn't capture the differences
    • Would require a different feature architecture


DECISION 2: SwinIR Variants
───────────────────────────

You have: SwinIR with different pretrained_on values

Option A (What we recommend):
  SwinIR_denoise15 → Global ID 20
  SwinIR_denoise50 → Global ID 21
  SwinIR_gan → Global ID 22
  SwinIR_psnr → Global ID 23
  
  Benefits:
    • Each variant learns distinct representation
    • Captures that they're different effectively
    • Can learn when each is useful

Option B (Alternative - single ID):
  SwinIR → Global ID 20 (all variants)
  
  Would require:
    • Different feature architecture
    • Passing variant info explicitly
    • More complex integration
    
  Not recommended - use Option A


DECISION 3: Number of Tools
───────────────────────────

Current state:
  Globally: ~33 unique tools (with variants counted separately)
  Per task: 3-9 tools
  
This means:
  Feature builder learns 33 embeddings
  Weight network outputs variable-size weights (3-9 per task)
  
Scaling:
  If you add more tools: Registry handles automatically
  If you remove tools: Just delete from registry
  No code changes needed!


DECISION 4: When to Enforce Consistency
────────────────────────────────────────

Tools that appear in SAME task → Can share weights
Tools that appear in DIFFERENT tasks → Different embeddings likely

Example:
  In denoising: Restormer and XRestormer are both present
  Should they share embedding? NO, because:
    • Different architectures
    • Different training
    • Both learned to be useful together
    • Embeddings should distinguish them

Example 2:
  MAXIM appears in both denoising and dehazing
  Should embeddings be shared? NO, because:
    • Different training for each task
    • Different quality characteristics
    • Subtask parameters are different
    • Different effective architectures


DECISION 5: Feature Dimension (40D)
──────────────────────────────────

We chose: 5 + 16 + 8 + 8 + 3 = 40D

Breaking down:
  Quality (5D): Captured information about the image quality
  Tool (16D): Embedded representation of which tool produced it
  Task (8D): Context about what we're solving
  Stage (8D): Context about where we are in the pipeline
  Memory (3D): Historical information about the tool

Alternative sizes:
  If too large (>64D): Feature net gets slow, more parameters
  If too small (<32D): May lose information
  
Our choice (40D) balances:
  • Expressiveness (enough to distinguish tools)
  • Efficiency (reasonable compute)
  • Learnability (not too many parameters)
"""


# ============================================================================
# IMPLEMENTATION ROADMAP
# ============================================================================

"""
IMMEDIATE (Do Now):
──────────────────

1. ✓ Review tool_registry.py (already created)
2. ✓ Review soft_qmoe_fusion_flexible.py (already created)
3. ✓ Read FLEXIBLE_INTEGRATION_GUIDE.md (already created)
4. ✓ Verify your tools are in get_tasks_tools_mapping()


SHORT TERM (Next 2 hours):
──────────────────────────

1. Run tool_registry test:
   python pipeline/tool_registry.py
   
2. Review output - does it match your real tools?

3. If changes needed, edit get_tasks_tools_mapping()

4. Start integration following FLEXIBLE_INTEGRATION_GUIDE.md

5. Test with one degradation locally


MEDIUM TERM (Next 6 hours):
──────────────────────────

1. Complete full integration into the4kagent_pipeline.py

2. Collect training data (synthetic or real 4KAgent outputs)

3. Train the model:
   python train_soft_qmoe.py --mode synthetic --epochs 50
   
4. Load weights:
   checkpoint = torch.load("soft_qmoe_checkpoints/best.pt")
   model.load_state_dict(checkpoint["model_state"])

5. Validate fused results


LONG TERM (Ongoing):
────────────────────

1. Monitor tool performance in production

2. Add new tools as needed (just update registry)

3. Retrain periodically with accumulated data

4. Track which tools used for each image type

5. Optimize hyperparameters based on real results
"""


# ============================================================================
# ANSWERING YOUR SPECIFIC QUESTION ONE MORE TIME
# ============================================================================

"""
Q: "How do you suggest we handle the num_tools and assigning tools_id 
    to the tools which then will be used for embeddings and then tool features?"

A: 

┌─────────────────────────────────────────────────────────────────────────┐
│ HANDLE num_tools:                                                       │
│ ────────────────────                                                    │
│ • Don't fix it to 8                                                     │
│ • Use global_num_tools = registry.get_num_tools() at init time         │
│ • At inference, select num_tools_for_task on the fly                   │
│ • Let weight network output variable-size weights                       │
│                                                                         │
│ ASSIGN tool_ids:                                                        │
│ ──────────────────                                                      │
│ • Create a GLOBAL tool registry (done: tool_registry.py)               │
│ • Each unique tool gets unique ID (0-32)                               │
│ • Track task-to-tools mappings (done: get_tasks_tools_mapping)         │
│ • Use these IDs consistently everywhere                                │
│                                                                         │
│ USE IDs FOR EMBEDDINGS:                                                 │
│ ──────────────────────                                                  │
│ • Create embedding table: nn.Embedding(33, 16)                         │
│ • Each ID maps to 16-dim embedding (learned during training)           │
│ • At inference: tool_ids = [5, 7, 9, ...] → embeddings look them up  │
│                                                                         │
│ BUILD TOOL FEATURES:                                                    │
│ ────────────────────                                                    │
│ • Concatenate: quality + tool_embedding + task + stage + memory        │
│ • Result: 40D vector per tool                                          │
│ • Feed to weight network to get softmax weights                        │
└─────────────────────────────────────────────────────────────────────────┘

IMPLEMENTATION: Already provided in 4 files
  1. tool_registry.py - Global ID management
  2. soft_qmoe_fusion_flexible.py - Flexible architecture
  3. FLEXIBLE_INTEGRATION_GUIDE.md - Integration instructions
  4. ARCHITECTURE_COMPARISON.md - Design rationale

STATUS: Ready to integrate!
"""
