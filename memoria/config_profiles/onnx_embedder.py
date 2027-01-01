"""Quantized (UINT8) ONNX embedding profile for CPU ingestion.

Requires an exported ONNX model directory: set ``EMBEDDER_ONNX_PATH`` (in your
config.toml or via the environment) to it. ``EMBEDDER_ONNX_MODEL`` names the
file inside that directory.  Thread counts are the measured settings for a
4-core/8-thread desktop CPU (i7-4770); ``EMBEDDER_ONNX_THREADS = 0`` lets
onnxruntime choose.
"""

PROFILE = {
    "name": "onnx_embedder",
    "description": "UINT8 ONNX embedder with parallel execution; needs EMBEDDER_ONNX_PATH.",
    "settings": {
        "EMBEDDER_BACKEND": "onnx",
        "EMBEDDER_TORCH_THREADS": 4,
        "EMBEDDER_ONNX_MODEL": "model_uint8.onnx",
        "EMBEDDER_ONNX_THREADS": 0,
        "EMBEDDER_ONNX_INTER_OP_THREADS": 2,
        "EMBEDDER_ONNX_EXECUTION_MODE": "parallel",
        "EMBEDDER_MAX_SEQ_LENGTH": 128,
    },
}
