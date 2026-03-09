file_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/nafnet/inference.py"

with open(file_path, 'r') as f:
    lines = f.readlines()

new_lines = []
import_added = False
type_fixed = False

for line in lines:
    # 1. Add the missing import for SRModel
    if "from basicsr.models import" in line and not import_added:
        new_lines.append(line)
        new_lines.append("import basicsr.models.sr_model\n")
        import_added = True
        continue

    # 2. Force the model_type to 'SRModel' before creation
    if "model = create_model(opt)" in line and not type_fixed:
        new_lines.append("    opt['model_type'] = 'SRModel'  # Force use of SRModel because ImageRestorationModel is missing\n")
        new_lines.append(line)
        type_fixed = True
        continue
        
    new_lines.append(line)

with open(file_path, 'w') as f:
    f.writelines(new_lines)

print("Successfully switched to SRModel in inference.py")
