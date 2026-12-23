"""DriveVLA-W0 ROSS model components and NPU patch bootstrap.

These modules hold the model-specific ROSS/Qwen-VL code that lives outside
upstream ``transformers``.  The Qwen3-VL base model itself comes from the
installed ``transformers`` package; NPU kernel swaps are applied through
``mx_driving.patcher.QWen3VLNPU``.
"""
