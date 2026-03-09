import sys
import os

# Define paths
arch_dir = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/basicsr/models/archs"
nafnet_arch_file = os.path.join(arch_dir, "NAFNet_arch.py")
inference_file = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/nafnet/inference.py"

print(f"Patching files to include: {arch_dir}")

# --- 1. Patch inference.py to add the folder to sys.path ---
with open(inference_file, 'r') as f:
    lines = f.readlines()

new_lines_inf = []
path_added = False

for line in lines:
    if "import sys" in line and not path_added:
        new_lines_inf.append(line)
        # Add the directory to sys.path so Python can find local_arch.py
        new_lines_inf.append(f"sys.path.append('{arch_dir}')\n")
        path_added = True
    else:
        new_lines_inf.append(line)

with open(inference_file, 'w') as f:
    f.writelines(new_lines_inf)
print("- inference.py updated with sys.path")

# --- 2. Patch NAFNet_arch.py to fix the broken import ---
with open(nafnet_arch_file, 'r') as f:
    lines = f.readlines()

new_lines_arch = []
for line in lines:
    # Look for the complex import that is failing
    if "import Local_Base" in line:
        # Replace it with a simple local import
        new_lines_arch.append("from local_arch import Local_Base\n")
    else:
        new_lines_arch.append(line)

with open(nafnet_arch_file, 'w') as f:
    f.writelines(new_lines_arch)
print("- NAFNet_arch.py updated to import local_arch correctly")

print("Dependency fix complete.")
