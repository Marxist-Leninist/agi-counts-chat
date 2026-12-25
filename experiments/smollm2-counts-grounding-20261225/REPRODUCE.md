Run from a new isolated experiment working directory; fetch_pinned.py creates a sibling cache directory for the original public SGC6 assets. It verifies pinned SHA-256 before use or fails closed. Download includes official Apache-2.0 int8 ONNX and public ScAGI checkpoints; none are redistributed here. Use a one-CPU process and a bounded memory/timeout; don't access live user sessions.

    python fetch_pinned.py
    python -m pip install --no-cache-dir --target deps onnxruntime==1.20.1 tokenizers==0.21.4 numpy==2.5.5
    node --max-old-space-size=64 counts_retrieve.cjs
    PYTHONPATH=./deps OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 360s python run_model.py
    timeout 180s node --max-old-space-size=256 sgc61_baseline.cjs
    python field_test.py
    PYTHONPATH=./deps OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 180s python field_model.py

The source assay was performed with one isolated CPU and 3GiB virtual memory limit for each model process. The captured results include wall times, which vary across systems. Preserve published original receipts before rerunning (use a fresh work directory), since scripts write new local result files.
