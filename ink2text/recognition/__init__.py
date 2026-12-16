"""Stroke-to-text recognition pipeline.

Geometry and decoding modules in this package are deliberately free of torch
and UI imports so they can run in the bridge, CLI tools, and tests without a
model loaded.
"""
