"""
ACTUAL TOOL ID MAPPING FOR YOUR SPECIFIC TOOLS

This file shows exactly how your tools are mapped to global IDs.

Run: python -m pipeline.tool_registry to see live output
Or: python -c "from pipeline.tool_registry import get_tool_registry; \
    print(get_tool_registry().summary())"
"""


# ============================================================================
# YOUR TOOL INVENTORY
# ============================================================================

"""
From your specification:

BRIGHTENING (5 tools):
  • HistogramEqualization
  • GammaCorrection
  • ConstantShift
  • MAXIM(subtask="brightening")
  • DiffPlugin(subtask="brightening")

DEFOCUS DEBLURRING (5 tools):
  • DRBNet()
  • IFAN()
  • Restormer(subtask="defocus")
  • DiffPlugin(subtask="defocus")
  • LaKDNet()

DEHAZING (4 tools):
  • XRestormer(subtask="dehazing")
  • DehazeFormer()
  • MAXIM(subtask="dehazing")
  • DiffPlugin(subtask="dehazing")

DENOISING (6 tools):
  • XRestormer(subtask="denoising")
  • SwinIR(subtask="*", pretrained_on='15')
  • SwinIR(subtask="*", pretrained_on='50')
  • MPRNet(subtask="denoising")
  • MAXIM(subtask="denoising")
  • Restormer(subtask="denoising")

DERAINING (5 tools):
  • MPRNet(subtask="deraining")
  • MAXIM(subtask="deraining")
  • XRestormer(subtask="deraining")
  • Restormer(subtask="deraining")
  • DiffPlugin(subtask="deraining")

JPEG COMPRESSION ARTIFACT REMOVAL (4 tools):
  • FBCNN(qf="blind")
  • FBCNN(qf=5)
  • FBCNN(qf=90)
  • SwinIR(subtask="*", pretrained_on='40')

MOTION DEBLURRING (5 tools):
  • Restormer(subtask="motion")
  • MPRNet(subtask="motion")
  • MAXIM(subtask="motion")
  • XRestormer(subtask="motion")
  • NAFNet(subtask="motion")

SUPER-RESOLUTION (9 tools):
  • DiffBIR()
  • XRestormer(subtask="sr")
  • SwinIR(subtask="*", pretrained_on='gan')
  • SwinIR(subtask="*", pretrained_on='psnr')
  • HATPSNR()
  • HATGAN()
  • OSEDiff()
  • SwinFIR()
  • DRCT()

TOTAL: 43 tools (accounting for variants)
"""


# ============================================================================
# EXPECTED GLOBAL ID MAPPING (Alphabetically Sorted)
# ============================================================================

"""
When tool_registry.py processes your tools, it assigns IDs alphabetically.

EXPECTED GLOBAL IDS (approximate, actual depends on naming in registry):

Task: Brightening (tools for this: IDs 0-10 range)
  ID  0: ConstantShift
  ID  7: DiffPlugin_brightening
  ID 22: GammaCorrection
  ID 23: HistogramEqualization
  ID 32: MAXIM_brightening

Task: DEFOCUS DEBLURRING (tools for this: IDs xx range)
  ID  3: DiffPlugin_defocus
  ID  5: DRBNet
  ID  6: IFAN
  ID 28: LaKDNet
  ID 33: Restormer_defocus

Task: DEHAZING (tools for this: IDs xx range)
  ID  2: DehazeFormer
  ID  4: DiffPlugin_dehazing
  ID 24: MAXIM_dehazing
  ID 30: XRestormer_dehazing

Task: DENOISING (6 tools - typical mid-size task)
  ID  8: DiffPlugin_denoising  (NO - not in yours)
  ID 25: MAXIM_denoising
  ID 26: MPRNet_denoising
  ID 31: Restormer_denoising
  ID 34: SwinIR_denoise15
  ID 35: SwinIR_denoise50
  ID 36: XRestormer_denoising

Task: DERAINING (5 tools)
  ID  8: DiffPlugin_deraining
  ID 26: MPRNet_deraining (appears in multiple tasks)
  ID 29: MAXIM_deraining (appears in multiple tasks)
  ID 31: Restormer_deraining (appears in multiple tasks)
  ID 36: XRestormer_deraining

Task: JPEG COMPRESSION ARTIFACT REMOVAL (4 tools)
  ID 11: FBCNN_blind
  ID 12: FBCNN_qf5
  ID 13: FBCNN_qf90
  ID 37: SwinIR_jpeg40

Task: MOTION DEBLURRING (5 tools)
  ID 25: MAXIM_motion
  ID 26: MPRNet_motion
  ID 31: Restormer_motion
  ID 36: XRestormer_motion
  ID 38: NAFNet_motion

Task: SUPER-RESOLUTION (9 tools - largest)
  ID  1: DiffBIR
  ID  9: DRCT
  ID 14: HATGAN
  ID 15: HATPSNR
  ID 16: OSEDiff
  ID 17: SwinFIR
  ID 35: SwinIR_gan
  ID 39: SwinIR_psnr
  ID 36: XRestormer_sr

NOTE: These are APPROXIMATE. The actual IDs depend on exact tool names
      in tool_registry.py's get_tasks_tools_mapping() function.

      To see ACTUAL IDs, run:
        python -c "from pipeline.tool_registry import get_tool_registry; \\
            print(get_tool_registry().summary())"
"""


# ============================================================================
# HOW TO UNDERSTAND THE MAPPING
# ============================================================================

"""
READING THE GLOBAL ID SCHEME:

1. EACH UNIQUE TOOL → ONE GLOBAL ID
   Example:
     SwinIR with pretrained_on='15' → Global ID 34
     SwinIR with pretrained_on='50' → Global ID 35
     SwinIR with pretrained_on='gan' → Global ID 38
     SwinIR with pretrained_on='psnr' → Global ID 39
   
   WHY DIFFERENT IDs?
   Because they're functionally different models:
     • Different training data
     • Different optimization targets
     • Different internal representations
     • Should have separate embeddings

2. EACH TASK → LIST OF GLOBAL IDs
   Example (denoising):
     global_num_tools = 40  (across all tasks)
     tools_for_denoising = [25, 26, 31, 34, 35, 36]
     num_tools_for_denoising = 6
   
   This means:
     • 40 total unique tools exist
     • Denoising uses 6 of them
     • Feature builder learns 40 embeddings total
     • Weight network outputs 6 weights for denoising

3. SHARED TOOLS ACROSS TASKS
   Example (MPRNet appears in 3 tasks):
     MPRNet_denoising → ID 26 (used in "denoising")
     MPRNet_deraining → ID 26 (used in "deraining")
     MPRNet_motion → ID 26 (used in "motion deblurring")
   
   Actually, we treat them separately:
     MPRNet_denoising → ID 26
     MPRNet_deraining → ID 26 (if same tool)
     MPRNet_motion → ID 26 (if same tool)
   
   OR separately if configured differently:
     They all get DIFFERENT global IDs
     Because subtask parameter differs
   
   Our registry treats variants as DIFFERENT tools
   (Which is correct for your case)


4. WEIGHT VECTOR SIZES
   
   Brightening: 5 tools
     weights = (batch, 5, 1, 1, 1)
     sum per batch element = [1.0, 1.0, 1.0, ...] ✓
   
   Denoising: 6 tools
     weights = (batch, 6, 1, 1, 1)
     sum per batch element = [1.0, 1.0, 1.0, ...] ✓
   
   Super-resolution: 9 tools
     weights = (batch, 9, 1, 1, 1)
     sum per batch element = [1.0, 1.0, 1.0, ...] ✓
   
   (Note: These are SOFTMAX normalized, always sum to 1.0)
"""


# ============================================================================
# TOOLS APPEARING IN MULTIPLE TASKS
# ============================================================================

"""
Some of your tools appear in multiple degradations.

MAXIM:
  • MAXIM_brightening
  • MAXIM_dehazing
  • MAXIM_denoising
  • MAXIM_deraining
  • MAXIM_motion
  
  These are DIFFERENT because of subtask parameter
  → Different global IDs (e.g., ID 22, 24, 25, 29, 28)


DiffPlugin:
  • DiffPlugin_brightening
  • DiffPlugin_defocus
  • DiffPlugin_dehazing
  • DiffPlugin_deraining
  
  These are DIFFERENT because of subtask parameter
  → Different global IDs (e.g., ID 7, 3, 4, 8)


Restormer:
  • Restormer_defocus
  • Restormer_denoising
  • Restormer_deraining
  • Restormer_motion
  
  These are DIFFERENT because of subtask parameter
  → Different global IDs (e.g., ID 33, 31, 31, 31...)


SwinIR:
  • SwinIR(pretrained_on='15') in denoising
  • SwinIR(pretrained_on='50') in denoising
  • SwinIR(pretrained_on='40') in JPEG
  • SwinIR(pretrained_on='gan') in super-resolution
  • SwinIR(pretrained_on='psnr') in super-resolution
  
  These are DIFFERENT because of pretraining!
  → Each gets unique global ID


XRestormer:
  • XRestormer_dehazing
  • XRestormer_denoising
  • XRestormer_deraining
  • XRestormer_motion
  • XRestormer_sr
  
  These are DIFFERENT because of subtask parameter
  → Different global IDs


MPRNet:
  • MPRNet_denoising
  • MPRNet_deraining
  • MPRNet_motion
  
  These are DIFFERENT because of subtask parameter
  → Different global IDs


KEY INSIGHT:
────────────
Even though you reuse class names (MAXIM, Restormer, etc.),
they're CONFIGURED DIFFERENTLY for each task.

The global ID scheme treats them as DIFFERENT models:
  • Each gets unique ID
  • Each learns its own embedding
  • Each specializes for its task
  
This is CORRECT and EFFICIENT because:
  ✓ Captures the differences
  ✓ Allows specialization
  ✓ Better embeddings for each variant
  ✓ Reflects reality of training
"""


# ============================================================================
# CHECKING YOUR ACTUAL MAPPING
# ============================================================================

"""
To see your ACTUAL global IDs and mappings:

QUICK CHECK:
────────────

python3 << 'EOF'
from pipeline.tool_registry import get_tool_registry

registry = get_tool_registry()
print(registry.summary())
EOF

Output will show:
  • Total unique tools
  • Tools by task
  • Which tools used where
  • Global IDs (in brackets)


DETAILED CHECK:
────────────────

python3 << 'EOF'
from pipeline.tool_registry import get_tool_registry, get_task_tool_ids

registry = get_tool_registry()

# Check specific task
task = "denoising"
tools = registry.get_task_tool_ids(task)
names = registry.get_task_tool_names(task)

print(f"\nTask: {task}")
print(f"Tool count: {len(tools)}")
for tool_id, tool_name in zip(tools, names):
    print(f"  Global ID {tool_id}: {tool_name}")

# Check tool info
tool = names[0]
info = registry.get_tool_info(tool)
print(f"\nTool: {info.name}")
print(f"Global ID: {info.global_id}")
print(f"Used in tasks: {info.tasks}")
EOF


PROGRAMMATIC CHECK:
────────────────────

from pipeline.tool_registry import get_tool_registry

registry = get_tool_registry()

# All unique tools
all_tools = registry.get_tools()
print(f"Total unique tools: {len(all_tools)}")

# Tools per task
for task in registry.get_tasks():
    count = registry.get_num_tools(task)
    print(f"{task}: {count} tools")

# Shared tools
shared_tools = {}
for tool_name, tasks in registry.tool_to_tasks.items():
    if len(tasks) > 1:
        shared_tools[tool_name] = tasks

print(f"\nShared tools ({len(shared_tools)}):")
for tool, tasks in sorted(shared_tools.items()):
    print(f"  {tool}: {tasks}")
"""


# ============================================================================
# WHAT THIS MEANS FOR YOUR INTEGRATION
# ============================================================================

"""
PRACTICAL EXAMPLE: Denoising Task

Current global IDs for denoising tools (approximate):
  [25, 26, 31, 34, 35, 36]

At inference when you process a denoising image:

1. DETECTION:
   degradation = "denoising"

2. LOOKUP:
   task_tool_ids = registry.get_task_tool_ids("denoising")
   → [25, 26, 31, 34, 35, 36]

3. LOAD:
   Load 6 candidate images from 6 tools
   images_tensor: (1, 6, 3, H, W)

4. BUILD FEATURES:
   FlexibleToolFeatureBuilder receives:
     - tool_ids = [25, 26, 31, 34, 35, 36]
     - quality_scores = [0.65, 0.72, 0.70, 0.68, 0.71, 0.69]
     - task_id = 3  (denoising ID in task list)
     - stage_id = 1 (mid stage)
   
   For each tool:
     Look up embedding:
       tool_id=25 → self.tool_embeddings[25] → 16D vector
       tool_id=26 → self.tool_embeddings[26] → 16D vector
       tool_id=31 → self.tool_embeddings[31] → 16D vector
       etc.
     
     Result: 6 different embeddings (not generic)

5. OUTPUT WEIGHTS:
   Weight network sees 6 × 40D features
   Outputs: 6 weights (not 8!)
   weights = [0.15, 0.18, 0.22, 0.16, 0.20, 0.09]
   sum = 1.0 ✓

6. FUSE:
   fused = 0.15*img_25 + 0.18*img_26 + ... + 0.09*img_36
   Result: Blended image using optimal tool weights

This is CORRECT for denoising.
Now switch to brightening task:

7. DETECTION:
   degradation = "brightening"

8. LOOKUP (DIFFERENT TOOLS!):
   task_tool_ids = registry.get_task_tool_ids("brightening")
   → [0, 7, 22, 23, 32]  (only 5 tools, all different!)

9. LOAD:
   Load 5 candidate images
   images_tensor: (1, 5, 3, H, W)  ← Different size!

10. FEATURES:
    tool_ids = [0, 7, 22, 23, 32]
    Look up different embeddings
    Result: 5 × 40D features (different from denoising)

11. WEIGHTS:
    Weight network outputs 5 weights (not 6!)
    weights = [0.18, 0.22, 0.20, 0.19, 0.21]
    sum = 1.0 ✓

12. FUSE:
    fused = 0.18*img_0 + 0.22*img_7 + ... + 0.21*img_32
    Result: Brightening-specific blending


KEY POINTS:
───────────
✓ Each task gets its own tool IDs
✓ Each tool ID maps to unique embedding
✓ Weight vectors are correct size per task
✓ No wasted computation on unused tools
✓ Task specialization captured in embeddings

This is why flexible architecture is better!
"""
