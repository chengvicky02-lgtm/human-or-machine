# Implementation plan

The project started on December 19, 2026 in an empty workspace. The host reports Windows, Python 3.13.13, uv 0.10.9, an AMD Ryzen 9 9955HX with 32 logical processors and 31.2 GiB host RAM, about 389 GB free storage, and an NVIDIA RTX 5070 Laptop GPU with about 8 GiB VRAM and driver 591.97. Torch 2.8.0+cu128 passed a CUDA kernel probe. The CPU profile also supports MPS on suitable Apple systems.

Public metadata and archive listings responded after a network-enabled shell request. SONICS offers Suno and Udio archive members plus real-track YouTube IDs. FakeMusicCaps provides a 12.9 GB synthetic ZIP with five generator folders. Its human source is MusicCaps, a separate acquisition. Start by probing individual ZIP members and using openly licensed human recordings where primary source audio cannot be verified. Keep a common human holdout and report source confounding when real and synthetic sources differ.

Target 3,000 tracks if selective download and extraction throughput allow it. Start with an independently sampled pilot at roughly 600–1,200 tracks with equal human and AI counts. Initial cost estimate is minutes for MFCC and CNN and tens of minutes for a frozen AST pass and final-block tuning on CUDA. These are estimates to replace with recorded runtimes. Keep the pilot budget smaller if throughput or memory requires it.

First verify decoding, grouping, and disjoint splits. Train MFCC logistic regression, a log-mel CNN and a frozen AST linear probe on identical splits. Tune the final AST block if hardware permits. Then run the cross-generator and perturbation evaluations, source controls, and matched augmentation comparison. Generate figures and wire the Gradio demo to valid checkpoints after core results are available.
