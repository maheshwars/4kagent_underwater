file_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/nafnet/inference.py"

# This code block forces the class into the registry immediately
force_registry_code = """
# --- FINAL REGISTRY FIX ---
try:
    print("Attempting to force-register NAFNetLocal...")
    from basicsr.utils.registry import ARCH_REGISTRY
    import sys
    
    # Path where NAFNet_arch.py lives
    arch_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/basicsr/models/archs"
    if arch_path not in sys.path:
        sys.path.append(arch_path)
        
    # Import the class
    from NAFNet_arch import NAFNetLocal
    
    # Force it into the registry under the exact name the config wants
    ARCH_REGISTRY._obj_map['NAFNetLocal'] = NAFNetLocal
    print("✅ SUCCESS: NAFNetLocal is now manually registered!")
    
except Exception as e:
    print(f"❌ Registry Fix Failed: {e}")
# --------------------------
"""

with open(file_path, 'r') as f:
    lines = f.readlines()

new_lines = []
injected = False

for line in lines:
    # We insert this right after the first 'if __name__' block or imports
    # Finding 'import torch' is a safe bet to ensure basic env is ready
    if "import torch" in line and not injected:
        new_lines.append(line)
        new_lines.append(force_registry_code)
        injected = True
    else:
        new_lines.append(line)

with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("Applied Final Registry Fix to inference.py")
