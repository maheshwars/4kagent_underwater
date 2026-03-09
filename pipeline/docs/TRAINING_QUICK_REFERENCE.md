"""
QUICK REFERENCE: Soft Q-MoE Training Setup

This is a condensed quick-start guide. For detailed explanations, see TRAINING_GUIDE.md
"""

# ============================================================================
# FILE STRUCTURE
# ============================================================================

"""
4KAgent/pipeline/
├── soft_qmoe_fusion.py                   # Core model + inference
├── soft_qmoe_training.py                 # Training framework + losses
├── soft_qmoe_training_data.py            # Data loading utilities
├── train_soft_qmoe.py                    # Training script (main entry point)
├── SOFT_FUSION_INTEGRATION_GUIDE.md      # Integration into pipeline
├── TRAINING_GUIDE.md                     # Detailed loss & training theory
└── TRAINING_QUICK_REFERENCE.md           # This file
"""

# ============================================================================
# QUICK START TRAINING
# ============================================================================

"""
STEP 1: Install Dependencies
    pip install torch torchvision torchaudio

STEP 2: Test with Synthetic Data (2 minutes)
    python train_soft_qmoe.py --mode synthetic --epochs 5 --batch_size 4
    
    Expected output:
        Epoch 1/5, Batch 0: Total Loss = 3.2341
        Epoch 1/5, Batch 10: Total Loss = 2.8912
        ...
        Epoch 5 - Train Loss: 1.2345, Eval Loss: 1.3456
        Saved best checkpoint at epoch 5

STEP 3: Full Training on Real Data (2-8 hours)
    # Option A: Collect 4KAgent outputs
    for i in {1..10}; do
        python -m the4kagent_pipeline --input image_$i.jpg --output ./outputs_$i
    done
    
    # Option B: Train on collected outputs
    python train_soft_qmoe.py \
        --mode real \
        --output_dir ./collected_outputs \
        --epochs 100 \
        --batch_size 8
        
    Checkpoints saved to: ./soft_qmoe_checkpoints/

STEP 4: Use Trained Model
    # In the4kagent_pipeline.py:
    checkpoint = torch.load("./soft_qmoe_checkpoints/best.pt")
    fusion_model.load_state_dict(checkpoint["model_state"])
"""

# ============================================================================
# COMMAND REFERENCE
# ============================================================================

"""
SYNTHETIC DATA EXPERIMENTS:

# Very quick test (verify code works)
python train_soft_qmoe.py --mode synthetic --num_samples 20 --batch_size 2 --epochs 2 --image_size 128

# Quick baseline (1 GPU hour)
python train_soft_qmoe.py --mode synthetic --num_samples 100 --batch_size 8 --epochs 20 --image_size 256

# Full unsupervised training (4-8 GPU hours)
python train_soft_qmoe.py --mode synthetic --num_samples 1000 --batch_size 8 --epochs 100 --image_size 512


REAL DATA EXPERIMENTS:

# After collecting 4KAgent outputs to ./4k_outputs/

# Quick validation (2-4 GPU hours)
python train_soft_qmoe.py --mode real --output_dir ./4k_outputs --epochs 30 --batch_size 8

# Production training (8-24 GPU hours)
python train_soft_qmoe.py --mode real --output_dir ./4k_outputs --epochs 200 --batch_size 8 --patience 30


CUSTOM CONFIGURATIONS:

# High resolution training
python train_soft_qmoe.py --mode synthetic --image_size 1024 --batch_size 4 --epochs 50

# Fast iteration (low resolution)
python train_soft_qmoe.py --mode synthetic --image_size 128 --batch_size 16 --epochs 10

# More tools (up to 16)
python train_soft_qmoe.py --mode synthetic --num_tools 16 --batch_size 4

# Custom learning rate
python train_soft_qmoe.py --lr 5e-5 --weight_decay 1e-4

# Save to specific directory
python train_soft_qmoe.py --checkpoint_dir ./my_experiment_1/
"""

# ============================================================================
# LOSS FUNCTION QUICK SUMMARY
# ============================================================================

"""
UNSUPERVISED LOSS (No Ground Truth Needed):

L_total = 1.0·L_quality + 0.1·L_entropy + 0.1·L_diversity + 0.05·L_uncertainty

┌──────────────┬────────────────────────────────┬────────────┐
│ Loss         │ What it does                   │ Weight     │
├──────────────┼────────────────────────────────┼────────────┤
│ L_quality    │ High weights for good tools   │ 1.0 (main) │
│ L_entropy    │ Prevent single-tool dominance │ 0.1        │
│ L_diversity  │ Balanced contributions (5-70%)│ 0.1        │
│ L_uncertainty│ Match uncertainty to diversity│ 0.05       │
└──────────────┴────────────────────────────────┴────────────┘

SEMI-SUPERVISED LOSS (With Ground Truth):

If you have GT images:
    L_total = L_unsupervised + 0.5·L_lpips

LPIPS = Learned Perceptual Image Patch Similarity (uses pre-trained CNN)
"""

# ============================================================================
# EXPECTED CONVERGENCE
# ============================================================================

"""
LOSS CURVE OVER TIME:

Epoch  Train Loss    Eval Loss    Pattern
─────  ──────────    ─────────    ────────────────────────
1      15.2          16.1         ↓ Fast initial decrease
5      8.3           8.9          ↓
10     4.2           4.5          ↓ Slower decrease
20     2.1           2.3          → Plateau approaching
30     1.8           2.0          → Converged
40     1.7           2.1          → Eval worsens (overfit)
50     1.6           2.2          → Early stop here!

✓ GOOD: Train decreases smoothly, eval follows
✗ BAD: Eval increases while train decreases (overfitting)

Early stopping triggers when eval loss stops improving for K epochs (default K=10)
"""

# ============================================================================
# MONITORING TRAINING
# ============================================================================

"""
Watch the training logs in real-time:

    tail -f ./soft_qmoe_checkpoints/logs/training_*.log

Key metrics to watch:

    Loss components:
    ✓ loss_quality should ↓ (becomes more negative)
    ✓ loss_entropy should ↓ to 0.3-0.5 range
    ✓ loss_diversity should ↓ to near 0
    ✓ loss_uncertainty should oscillate around 0.5

    Weight statistics:
    ✓ weights should NOT stay uniform (w_i ≈ 1/n)
    ✓ weights should diverge (some > others)
    ✓ min(weights) should be > 0.05
    ✓ max(weights) should be < 0.7

    Loss trajectory:
    ✓ Should decrease without NaN/Inf
    ✓ Occasional small oscillations are OK
    ✓ After 20-50 epochs, should plateau

After training, check results:
    
    cat ./soft_qmoe_checkpoints/training_log.json
    
    This logs final loss values and can be plotted
"""

# ============================================================================
# HYPERPARAMETER TUNING
# ============================================================================

"""
If training isn't working, try these adjustments:

LOSS NOT DECREASING:
    → Increase learning rate: --lr 5e-4
    → Check data is loading correctly
    → Verify batch size is reasonable (try --batch_size 4)

WEIGHTS COLLAPSE TO SINGLE TOOL:
    → Increase entropy: modify UnsupervisedQMoELoss(weight_entropy=0.2)
    → Training not long enough: --epochs 100

TRAINING UNSTABLE (loss spikes):
    → Decrease learning rate: --lr 1e-5
    → Increase batch size: --batch_size 16
    → Add gradient clipping (already implemented)

SLOW CONVERGENCE:
    → Reduce image size: --image_size 256
    → Increase batch size: --batch_size 16
    → Reduce number of workers: --num_workers 0

OUT OF MEMORY:
    → Reduce batch size: --batch_size 2
    → Reduce image size: --image_size 256
    → Reduce fusion_feature_channels in soft_qmoe_fusion.py
"""

# ============================================================================
# LOADING AND USING TRAINED WEIGHTS
# ============================================================================

"""
OPTION 1: Load in inference code

    import torch
    from soft_qmoe_fusion import SoftQMoEFusion, ToolFeatureBuilder
    
    # Load trained weights
    checkpoint = torch.load("./soft_qmoe_checkpoints/best.pt")
    
    # Create models
    feature_builder = ToolFeatureBuilder(num_tools=8, num_tasks=8, num_stages=3)
    fusion_model = SoftQMoEFusion(feature_dim=40)
    
    # Load weights
    feature_builder.load_state_dict(checkpoint["feature_builder_state"])
    fusion_model.load_state_dict(checkpoint["model_state"])
    
    # Use for inference
    feature_builder.eval()
    fusion_model.eval()
    # ... inference code ...

OPTION 2: Use trainer utility

    from soft_qmoe_training import QMoETrainer
    
    trainer = QMoETrainer(fusion_model, feature_builder, loss_fn)
    trainer.load_checkpoint(Path("./soft_qmoe_checkpoints/best.pt"))
    # trainer.model and trainer.feature_builder now have weights

OPTION 3: Integrate into The4KAgent

    # In The4KAgent._initialize_soft_fusion():
    
    checkpoint_path = Path("./soft_qmoe_checkpoints/best.pt")
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.soft_moe_pipeline.soft_moe_fusion.load_state_dict(
            checkpoint["model_state"]
        )
        self.soft_moe_pipeline.feature_builder.load_state_dict(
            checkpoint["feature_builder_state"]
        )
"""

# ============================================================================
# TYPICAL WORKFLOW
# ============================================================================

"""
1. DEVELOPMENT PHASE (Day 1-2):
   ✓ Run synthetic data experiment: 20 min
   ✓ Verify training works (losses decrease)
   ✓ Check individual loss components
   ✓ Adjust hyperparameters if needed
   
   Command:
   python train_soft_qmoe.py --mode synthetic --epochs 20

2. COLLECTION PHASE (Day 2-3):
   ✓ Run 4KAgent on 100-500 diverse images
   ✓ Save all tool outputs in ./outputs_* directories
   ✓ Collate into single directory: ./training_data/
   
   Command:
   for i in {1..100}; do
       python -m the4kagent_pipeline --input image_$i.jpg \
           --output ./training_data/output_$i
   done

3. TRAINING PHASE (Day 3-5):
   ✓ Train on collected real data
   ✓ Monitor loss curves and checkpoints
   ✓ Early stopping when validation loss plateaus
   
   Command:
   python train_soft_qmoe.py --mode real --output_dir ./training_data \
       --epochs 200 --patience 20

4. VALIDATION PHASE (Day 5):
   ✓ Load best.pt weights
   ✓ Test on held-out images
   ✓ Compare fused quality vs. hard selection
   ✓ Verify on different degradation types
   
   Command:
   # Use trained weights in evaluation script

5. DEPLOYMENT PHASE:
   ✓ Copy best.pt to production
   ✓ Integrate into main pipeline
   ✓ Enable soft fusion in config
   ✓ Monitor performance in production
"""

# ============================================================================
# TROUBLESHOOTING QUICK CHECKLIST
# ============================================================================

"""
□ Code doesn't run at all
  → pip install torch torchvision
  → python -c "import torch; print(torch.__version__)"

□ Loss doesn't decrease
  → Try 10x higher learning rate: --lr 1e-3
  → Check data is loading: add print() in train_step
  → Run on synthetic data first (simpler)

□ GPU out of memory
  → Reduce batch_size: --batch_size 2
  → Reduce image_size: --image_size 256

□ Weights stay uniform (not differentiating)
  → Increase entropy weight in loss
  → Training not long enough

□ Fused quality worse than best input
  → Loss weights are wrong
  → Quality scores not properly normalized
  → Try semi-supervised with GT images

□ Everything works but unclear how to save weights
  → Weights auto-saved to checkpoints/ directory
  → best.pt = best model checkpoint
  → Use torch.load("best.pt") to load
"""

print("✓ Quick reference guide complete!")
