file_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/nafnet/inference.py"

with open(file_path, 'r') as f:
    lines = f.readlines()

new_lines = []
fixed = False

for line in lines:
    # We find the place where the model is created
    if "model = create_model(opt)" in line and not fixed:
        # We insert the fix right before it
        new_lines.append("    opt['model_type'] = 'ImageRestorationModel_basicsr'  # Hotfix for BasicSR 1.4.2\n")
        new_lines.append(line)
        fixed = True
    else:
        new_lines.append(line)

with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("Successfully patched model name in inference.py")
