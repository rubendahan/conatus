"""Shared numerical kernels (base layer): one implementation of each numerical decision that
several modules take, so that a fix reaches every caller at once.

``pencil``: balanced dense pencil, QZ, finite/infinite split, backward residuals.

The package imports NumPy, SciPy and ``conatus.errors`` only, so every layer of the library can
use it. Its names are internal: the public entry points stay where they are documented.
"""
