import os

file_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/nafnet/inference.py"

with open(file_path, 'r') as f:
    lines = f.readlines()

new_lines = []
padding_def = """
import torch.nn.functional as F

def padding(img_lq, window_size=32):
    _, _, h, w = img_lq.size()
    mod_pad_h = (window_size - h % window_size) % window_size
    mod_pad_w = (window_size - w % window_size) % window_size
    img_lq = F.pad(img_lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
    return img_lq
"""

import_fixed = False

for line in lines:
    # 1. Remove 'padding' from the import line so it stops crashing
    if "from basicsr.utils import" in line and "padding" in line:
        line = line.replace(", padding", "")
        line = line.replace(" padding,", "") 
        import_fixed = True
    
    new_lines.append(line)

    # 2. Add the missing function definition right after imports (e.g. after line 18)
    if import_fixed and "import" not in line and "def" not in line and len(padding_def) > 0:
        new_lines.append(padding_def)
        padding_def = "" # Clear it so we don't add it twice

with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("Successfully injected 'padding' function and fixed imports.")
