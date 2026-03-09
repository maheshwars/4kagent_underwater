import numpy as np
import os
from PIL import Image
import scipy.ndimage
from utils.expert_IQA_eval import compute_iqa_metric_score_batch
import shutil


def get_2d_window(size, window_type='hann'):
    """
    Creates a 2D weighting window (e.g., Hann window) for smooth blending.
    """
    if window_type == 'hann':
        # Create 1D Hann window
        win_1d = np.hanning(size)
        # Create 2D window by outer product
        win_2d = np.outer(win_1d, win_1d)
    else:
        # Default to box window (no smoothing) if unknown
        win_2d = np.ones((size, size))
    return win_2d

def compute_local_score(patch_array):
    """
    Calculates a quality score for a patch based on Local Gradient Magnitude.
    Higher score = sharper/more detailed patch.
    """
    # Convert to grayscale for gradient calculation if needed
    if patch_array.shape[-1] == 3:
        gray = np.dot(patch_array[...,:3], [0.2989, 0.5870, 0.1140])
    else:
        gray = patch_array

    # Calculate gradients (Sobel-like using np.gradient)
    gy, gx = np.gradient(gray)
    magnitude = np.sqrt(gx**2 + gy**2)
    
    # The score is the mean gradient magnitude (average sharpness)
    return np.mean(magnitude)

class OLAFuser:
    """
    Helper class to encapsulate the fusion logic. 
    (You can merge this into your main pipeline class).
    """

    def fuse_images_ola_with_batch_iqa(self, image_paths, output_path, patch_size=64, stride=32, temperature=0.3):
        """
        Fuses images using Overlap-Add (OLA) with batch IQA scoring.
        
        Args:
            temperature (float): Controls fusion sharpness. 
                                < 1.0: Winner-takes-all (Sharper, potential seams).
                                > 1.0: Smoother blending (Blurrier, less seams).
                                Default 1.0.
        """
        
        # --- 1. Setup & Directory Management ---
        if not image_paths:
            raise ValueError("Input lists cannot be empty.")
        
        if os.path.splitext(output_path)[1]: 
            output_dir = os.path.dirname(output_path)
        else:
            output_dir = output_path

        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        patch_dir = os.path.join(output_dir, "img_patch")
        if os.path.exists(patch_dir):
            shutil.rmtree(patch_dir)
        os.makedirs(patch_dir, exist_ok=True)

        try:
            # --- 2. Load Images ---
            loaded_images = []
            target_size = None

            print(f"Loading images... (Temperature: {temperature})")
            for path in image_paths:
                img = Image.open(path).convert("RGB")
                if target_size is None:
                    target_size = img.size
                elif img.size != target_size:
                    img = img.resize(target_size)
                loaded_images.append(np.array(img, dtype=np.float32))

            image_stack = np.array(loaded_images)
            n_images, h, w, c = image_stack.shape

            # --- 3. Extract Patches ---
            print(f"Extracting patches to '{patch_dir}'...")
            
            patch_coordinates = [] 
            all_patch_paths = [] 
            
            patch_idx = 0
            for y in range(0, h - patch_size + 1, stride):
                for x in range(0, w - patch_size + 1, stride):
                    patch_coordinates.append((y, x))
                    patches = image_stack[:, y:y+patch_size, x:x+patch_size, :]
                    
                    for tool_idx in range(n_images):
                        p_filename = f"p_{patch_idx:06d}_t{tool_idx}.png"
                        full_p_path = os.path.join(patch_dir, p_filename)
                        Image.fromarray(patches[tool_idx].astype(np.uint8)).save(full_p_path)
                        all_patch_paths.append(full_p_path)
                    
                    patch_idx += 1

            total_patches_per_tool = patch_idx
            expected_total_scores = total_patches_per_tool * n_images

            # --- 4. Batch Scoring ---
            print("Calculating IQA scores for batch...")
            # (Assuming you fixed the list vs folder issue in your IQA function)
            raw_scores = compute_iqa_metric_score_batch(all_patch_paths)
            
            if len(raw_scores) != expected_total_scores:
                raise ValueError(f"Mismatch! Expected {expected_total_scores} scores, got {len(raw_scores)}")

            # --- 5. Fusion with Temperature ---
            print("Fusing patches...")
            
            accumulator_buffer = np.zeros((h, w, c), dtype=np.float32)
            normalization_mask = np.zeros((h, w, c), dtype=np.float32)
            
            window = get_2d_window(patch_size) 
            window_3d = window[:, :, np.newaxis]

            scores_matrix = np.array(raw_scores).reshape((total_patches_per_tool, n_images))

            for idx, (y, x) in enumerate(patch_coordinates):
                patches = image_stack[:, y:y+patch_size, x:x+patch_size, :]
                current_scores = scores_matrix[idx]

                # --- SOFTMAX WITH TEMPERATURE ---
                # 1. Shift scores for stability (centered around 0)
                shifted_scores = current_scores - np.max(current_scores)
                
                # 2. Apply Temperature scaling
                #    (shifted_scores / T)
                scaled_scores = shifted_scores / temperature
                
                # 3. Exponentiate
                exp_scores = np.exp(scaled_scores)
                
                # 4. Normalize
                weights = exp_scores / (np.sum(exp_scores) + 1e-8)
                
                weights_reshaped = weights[:, np.newaxis, np.newaxis, np.newaxis]

                # --- Weighted Aggregation ---
                weighted_patch_sum = np.sum(patches * weights_reshaped, axis=0)
                windowed_patch = weighted_patch_sum * window_3d
                weight_mask = window_3d

                accumulator_buffer[y:y+patch_size, x:x+patch_size, :] += windowed_patch
                normalization_mask[y:y+patch_size, x:x+patch_size, :] += weight_mask

            # --- 6. Reconstruction ---
            non_zero_mask = normalization_mask > 1e-8
            final_image_array = np.zeros_like(accumulator_buffer)
            final_image_array[non_zero_mask] = (
                accumulator_buffer[non_zero_mask] / normalization_mask[non_zero_mask]
            )

            final_image_array = np.clip(final_image_array, 0, 255).astype(np.uint8)
            final_image = Image.fromarray(final_image_array)

            if os.path.isdir(output_path) or not os.path.splitext(output_path)[1]:
                final_save_path = os.path.join(output_path, "fused_img_ola_iqa.png")
            else:
                final_save_path = output_path
                
            final_image.save(final_save_path)
            print(f"Fused image saved to: {final_save_path}")
            
            return final_save_path

        except Exception as e:
            print(f"Error during OLA fusion: {e}")
            raise e
        finally:
            if os.path.exists(patch_dir):
                shutil.rmtree(patch_dir)
