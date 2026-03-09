file_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/nafnet/inference.py"
arch_file_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/basicsr/models/archs/NAFNet_arch.py"

# The code block we want to inject
injection_code = f"""
# --- INJECTION START: Manually load NAFNet Architecture ---
import importlib.util
import sys
try:
    spec = importlib.util.spec_from_file_location("NAFNet_arch", r"{arch_file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["NAFNet_arch"] = module
    spec.loader.exec_module(module)
    print("Successfully loaded NAFNet_arch locally.")
except Exception as e:
    print(f"Failed to load NAFNet_arch: {{e}}")
# --- INJECTION END ---
"""

with open(file_path, 'r') as f:
    lines = f.readlines()

new_lines = []
injected = False

for line in lines:
    # We inject this right after the generic imports (e.g., after 'import torch')
    if "import torch" in line and not injected:
        new_lines.append(line)
        new_lines.append(injection_code)
        injected = True
    else:
        new_lines.append(line)

with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("Injected architecture loader into inference.py")
