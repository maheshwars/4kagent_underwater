import torch
import torch.nn as nn

file_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/basicsr/models/archs/NAFNet_arch.py"

# The missing class definition
layernorm_code = """
class LayerNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x
"""

with open(file_path, 'r') as f:
    lines = f.readlines()

new_lines = []
class_injected = False

for line in lines:
    # 1. Remove the broken import
    if "from basicsr.models.archs.arch_util import LayerNorm2d" in line:
        new_lines.append("# " + line) # Comment it out
        continue
        
    # 2. Inject the class definition near the top (e.g. after imports)
    if "class NAFNet" in line and not class_injected:
        new_lines.append(layernorm_code)
        new_lines.append("\n")
        new_lines.append(line)
        class_injected = True
    else:
        new_lines.append(line)

with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("Successfully injected LayerNorm2d into NAFNet_arch.py")
