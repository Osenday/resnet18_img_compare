# selecting the version for CUDA

The issue is that PyTorch isn't detecting your GPU, causing
`torch.cuda.is_available()` to return False. You cannot "transfer" to the GPU if PyTorch doesn't see it as an available device.

The primary reason for this is typically an incorrect or incompatible PyTorch and CUDA Toolkit installation. PyTorch needs to be installed with the specific CUDA version that is compatible with your GPU drivers.

Verify the GPU and driver installation opening a terminal window or command prompt then run `nivida-smi` to see the NVIDIA GPU information and the installed CUDA driver version. In this case for the GTX 1050 is 12.6 version.

Check availability in the environment with:

```python
import torch
print(f"Is CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version used by PyTorch: {torch.version.cuda}")
```

If `Is CUDA available` is `False`, the current PyTorch environment is not set up correctly for your GPU. So, reinstall PyTorch with the correct CUDA version with:

```python
pip uninstall torch torchvision -y
```

To install PyTorch with the version 12.6 use:

```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```