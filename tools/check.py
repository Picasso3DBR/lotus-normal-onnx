import sys, numpy as np, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
x = np.random.default_rng(0).random((1, 3, 384, 512), dtype=np.float32)
y = s.run(None, {"image": x})[0]
assert y.shape == (1, 3, 384, 512) and np.isfinite(y).all(), y.shape
print("ok", y.shape, float(np.abs(y).mean()))
