#!/usr/bin/env python3
"""
Script to copy and rename result.png files from the output directory to a target directory.

This script:
1. Finds all result.png files in the output directory structure
2. Renames and copies each result.png to the target directory
3. Keeps the original result.png files in their original locations
"""

import os
import shutil
from pathlib import Path

# Configuration
OUTPUT_DIR = '/home/gpuuser6/maheshwar/4KAgent/dataset/UFO-120/TEST/out3'
RESULT_DIR = '/home/gpuuser6/maheshwar/4KAgent/dataset/UFO-120/TEST/4k'

def main():
    # Ensure result directory exists
    os.makedirs(RESULT_DIR, exist_ok=True)
    print(f"Target directory: {RESULT_DIR}")
    print(f"Processing files from: {OUTPUT_DIR}\n")
    
    # Counter for tracking
    moved_count = 0
    
    # Walk through the output directory
    for root, dirs, files in os.walk(OUTPUT_DIR):
        if 'result.png' in files:
            result_path = os.path.join(root, 'result.png')
            
            # Get the relative path from output directory
            rel_path = os.path.relpath(root, OUTPUT_DIR)
            parts = rel_path.split(os.sep)
            
            # Get the first-level folder name (e.g., 'set_f0', 'set_f2', etc.)
            folder_name = parts[0]
            
            # Create new filename
            new_name = f'{folder_name}.png'
            destination = os.path.join(RESULT_DIR, new_name)
            
            # Copy and rename the file (keeps original in place)
            try:
                shutil.copy2(result_path, destination)
                print(f"✓ Copied: {rel_path}/result.png -> {new_name}")
                moved_count += 1
            except Exception as e:
                print(f"✗ Error copying {result_path}: {e}")
    
    print(f"\n{'='*60}")
    print(f"Total files moved: {moved_count}")
    print(f"All result images are now in: {RESULT_DIR}")

if __name__ == '__main__':
    main()
