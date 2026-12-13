# Offline four-GPU job

Run these examples from the repository root. The scheduler must already have allocated four visible CUDA devices and a private persistent work directory. The build uses only the Python standard library. The runtime needs the project's [dependencies](../requirements.txt), including compatible PyTorch, NumPy, SciPy and scikit-learn. If XGBoost is unavailable in the image, add a local [xgboost-cpu 2.1.4 wheel](https://pypi.org/project/xgboost-cpu/2.1.4/#files) with --wheel. The builder accepts only the pinned manylinux2014 x86_64 release. The program unpacks it privately and never modifies the system installation.

    python zero423/cluster/build_app.py --output job.zip --package inbox/first.zip
    python job.zip --inbox inbox --work experiment --check
    python job.zip --inbox inbox --work experiment --pins additional.json

The builder includes only the required Python sources, the optional wheel and a map of trusted input hashes. Supply repeatable --pin NAME.zip=SHA256, an initial --pins FILE or --package PATH to compute the digest of a trusted local archive. Packages themselves stay outside job.zip. Both pin files are JSON objects mapping archive basenames to 64 hexadecimal SHA-256 digits. Use an empty object for an initially empty map. Only pinned packages are consumed.

Prepare input ZIPs containing data/TASK/provenance.json and all arrays for each included task, preserving relative names. Alternatively package completed air-cache/ batches produced by air_stream.py. Each package can expand to at most 32 GiB. The job generates CH separately. Use a fresh work directory for a different experiment. The --check action deploys code and validates currently available inputs without starting training. It reports packages that have yet to arrive.

For incremental arrivals, publish fully written ZIPs to the inbox by atomic rename. Update additional.json by atomic replacement with an extended pin map. The launcher checks for updates every 20 seconds. Changing an existing pin is rejected. The rolling coordinator writes results/rolling.json and uses the global 423-model freeze before scoring. Exit code 75 means the job paused after its idle limit (default 20 minutes). Resubmit the same application and command against the same persistent work directory to resume.

The portable launcher omits site-specific resource requests, device identifiers, private data and transfer credentials. It does not create or release a cluster allocation.
