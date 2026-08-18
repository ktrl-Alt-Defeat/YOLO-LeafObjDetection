"""
==============================================================================
YOLO11n Environment Verification Utility
==============================================================================

Purpose:
    Confirms that the active Python environment contains all required software
    packages, computer vision libraries, and hardware acceleration (CUDA/GPU)
    essential for future YOLO11n leaf detection development.

Why this file exists:
    Detects missing packages, incompatible versions, or CUDA configuration issues
    early before any dataset processing or model execution is attempted.

Verification Scope:
    1. Python version (>= 3.9 recommended)
    2. Ultralytics YOLO package installation & version
    3. PyTorch installation & version
    4. Torchvision installation & version
    5. CUDA hardware acceleration availability
    6. NVIDIA GPU device name(s) & VRAM capacity
    7. CUDA runtime version reported by PyTorch
    8. Ultralytics YOLO module importability

Safety Guarantees:
    - This script DOES NOT train a model.
    - This script DOES NOT download pretrained weights.
    - This script DOES NOT modify any dataset or checkpoint files.

Outputs:
    Prints a structured diagnostic report to the terminal.
==============================================================================
"""

import sys
import platform


def verify_environment():
    """
    Executes environment diagnostics and returns a boolean indicating overall health.
    """
    print("=" * 60)
    print("YOLO11n ENVIRONMENT VERIFICATION")
    print("=" * 60)
    
    all_passed = True
    
    # 1. Python Version Check
    py_major, py_minor, py_micro = sys.version_info[:3]
    py_str = f"{py_major}.{py_minor}.{py_micro}"
    if py_major >= 3 and py_minor >= 8:
        print(f"\nPython Version:\n    PASS ({py_str} on {platform.system()} {platform.release()})")
    else:
        print(f"\nPython Version:\n    FAIL ({py_str} - Python 3.9+ recommended)")
        all_passed = False

    # 2. PyTorch Check
    try:
        import torch
        torch_ver = torch.__version__
        print(f"\nPyTorch:\n    PASS (v{torch_ver})")
    except ImportError as e:
        print(f"\nPyTorch:\n    FAIL (Not installed: {e})")
        torch = None
        all_passed = False

    # 3. Torchvision Check
    try:
        import torchvision
        tv_ver = torchvision.__version__
        print(f"\nTorchvision:\n    PASS (v{tv_ver})")
    except ImportError as e:
        print(f"\nTorchvision:\n    WARNING (Not installed: {e})")

    # 4. CUDA & GPU Availability Check
    if torch is not None:
        cuda_avail = torch.cuda.is_available()
        if cuda_avail:
            cuda_ver = torch.version.cuda or "N/A"
            device_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            
            print(f"\nCUDA:\n    PASS (CUDA {cuda_ver} available, {device_count} device(s) detected)")
            print(f"\nGPU:\n    {gpu_name} ({total_vram_gb:.2f} GB VRAM)")
        else:
            print("\nCUDA:\n    INFO (CUDA not available - CPU mode only)")
            print("\nGPU:\n    N/A (CPU Mode)")
    else:
        print("\nCUDA:\n    FAIL (PyTorch unavailable)")
        all_passed = False

    # 5. Ultralytics Package Check
    try:
        import ultralytics
        ultra_ver = ultralytics.__version__
        print(f"\nUltralytics:\n    PASS (v{ultra_ver})")
    except ImportError as e:
        print(f"\nUltralytics:\n    FAIL (Not installed: {e})")
        all_passed = False

    # 6. Basic YOLO Import Check
    try:
        from ultralytics import YOLO
        print("\nYOLO framework:\n    PASS (Ultralytics YOLO class successfully imported)")
    except Exception as e:
        print(f"\nYOLO framework:\n    FAIL (Could not import YOLO: {e})")
        all_passed = False

    # Final Summary Status
    print("\n" + "=" * 60)
    print("MODULE 1 STATUS")
    print("=" * 60)
    if all_passed:
        print("PASSED")
    else:
        print("FAILED — Check missing dependencies above.")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = verify_environment()
    sys.exit(0 if success else 1)
