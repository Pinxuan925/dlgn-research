"""Controlled experiments for differentiable logic gate networks.

The package intentionally avoids eager imports here. In particular, reporting
only needs pandas and matplotlib and should not initialize PyTorch's OpenMP
runtime as a side effect of importing the package.
"""

