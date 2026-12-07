> [!Important]
> This tutorial has moved to the [NVIDIA Accelerated Computing Hub](https://github.com/NVIDIA/accelerated-computing-hub/tree/main/gpu-python-tutorial).
> Please head there for the latest version of this material.

> [!Note]
> This is a fork of [jacobtomlinson/gpu-python-tutorial](https://github.com/jacobtomlinson/gpu-python-tutorial) that adds a local [uv](https://docs.astral.sh/uv/) setup with switchable CUDA 12 / CUDA 13 environments. See [Running locally with uv](#running-locally-with-uv).

# GPU development with Python 101 Tutorial

**Welcome to the GPU Development in Python 101 tutorial.**

Since joining NVIDIA I’ve gotten to grips with the fundamentals of writing accelerated code in Python. I was amazed to discover that I didn’t need to learn C++ and I didn’t need new development tools. Writing GPU code in Python is easier today than ever, and in this tutorial, I will share what I’ve learned and how you can get started with accelerating your code.

In this tutorial we will cover:
- What is a GPU and why is it different to a CPU?
- An overview of the CUDA development model.
- Numba: A high performance compiler for Python.
- Writing your first GPU code in Python.
- Managing memory.
- Understanding what your GPU is doing with pyNVML (memory usage, utilization, etc).
- RAPIDS: A suite of GPU accelerated data science libraries.
- Working with Numpy style arrays on the GPU.
- Working with Pandas style dataframes on the GPU.
- Performing some scikit-learn style machine learning on the GPU.

Attendees will be expected to have a general knowledge of Python and programming concepts, but no GPU experience will be necessary. The key takeaway for attendees will be the knowledge that they don’t have to do much differently to get their code running on a GPU.

## Running the tutorial

This tutorial has been updated to run on [Google Colab](https://colab.google/) (as of Dec 2023) which allows anyone with a Google account to get an interactive Python environment with a GPU.

To run each notebook you need to click the link on the table below to open it in Colab, and then set the runtime to include a GPU. **You will need to do this for every notebook.**

To do this you need to:
- Select the arrow next to "Connect" in the top right
- Select "Change runtime type"
- Choose a GPU (the T4 is available in the free tier and is more than enough for this tutorial)
- Hit save

![](images/colab-runtime-type.png)

![](images/colab-t4.png)

## Running locally with uv

This fork adds a [uv](https://docs.astral.sh/uv/) project so the notebooks can run on your own NVIDIA GPU. The CUDA compiler pieces (NVVM, NVRTC) come from Python wheels inside the virtual environment, so no system CUDA Toolkit is needed for the Python notebooks, only a recent NVIDIA driver.

Pick the CUDA variant that matches your GPU:

| Extra | CUDA | GPUs | Driver |
| ----- | ---- | ---- | ------ |
| `cu12` | 12.x | Maxwell (GTX 9xx), Pascal (GTX 10xx), Volta and newer: compute capability 5.0+ | R525 or newer (R580 is the last branch for Maxwell/Pascal/Volta) |
| `cu13` | 13.x | Turing (RTX 20xx / GTX 16xx) and newer: compute capability 7.5+ | R580 or newer |

CUDA 13 cannot compile for GPUs older than Turing, so cards such as the GTX 970 or GTX 1050 must use `cu12`. The two extras are mutually exclusive and are both resolved in `uv.lock`.

```sh
uv sync --extra cu12                      # or: --extra cu13
uv run --extra cu12 python -c "from numba import cuda; cuda.detect()"
uv run --extra cu12 jupyter lab
```

Always pass the same `--extra` to `uv run`; otherwise uv may sync the environment back to the base packages and drop the CUDA ones.

To keep both variants installed side by side and switch without reinstalling, give each one its own environment:

```powershell
# PowerShell
$env:UV_PROJECT_ENVIRONMENT = '.venv-cu12'; uv sync --extra cu12
$env:UV_PROJECT_ENVIRONMENT = '.venv-cu13'; uv sync --extra cu13
```

```sh
# bash / zsh
UV_PROJECT_ENVIRONMENT=.venv-cu12 uv sync --extra cu12
UV_PROJECT_ENVIRONMENT=.venv-cu13 uv sync --extra cu13
```

### Multiple machines and WSL

`uv.lock` is committed and is universal: it records both CUDA variants for both Windows and Linux (WSL counts as Linux), so every machine syncs from the same file and picks its variant with `--extra`. Change dependencies (or run `uv lock --upgrade`) on one machine, commit the lock, and pull it on the others.

- Do not share one `.venv` between Windows and WSL. Clone the repository separately inside WSL (for example `~/projects`), which is also much faster than working through `/mnt/c`.
- CUDA on WSL 2 needs a Pascal or newer GPU, so a Maxwell card such as the GTX 970 has to run natively on Windows. Inside WSL, use the Windows NVIDIA driver; never install a Linux driver there.
- Machines without an NVIDIA GPU can run `uv sync` with no extra to get the CPU-only packages.

### Local notebook compatibility

| Notebooks | Local status |
| --------- | ------------ |
| 0.0 – 3.2 (Numba) | Run with the extra that matches your GPU. Notebooks 3.x download `numba.png` with `!wget`; on Windows use the copy in `images/numba.png` instead. |
| 4.0 pyNVML | Runs; `nvidia-ml-py` is already a dependency, so skip the `!pip install` cell. |
| 4.1 CUDA Array Interface | Runs; the PyTorch cell needs `torch` installed separately (for Maxwell/Pascal use the `cu126` wheels, PyTorch 2.14 or older). |
| 5.0 – 5.2 CuPy | Runs. The `cp.cuda.Device(1)` example needs a second GPU. |
| 6.0 cuDF, 7.0 cuML, 8.0 Dask | Need RAPIDS: Linux or WSL2 only, Volta (compute capability 7.0) or newer. The `rapidsai-csp-utils` install cells are for Colab only. Use Colab or a Linux machine with a supported GPU. |

### Extras

| Script | Description |
| ------ | ----------- |
| [`extras/monte_carlo_pi.py`](extras/monte_carlo_pi.py) | Estimates pi by Monte Carlo sampling with Numba on one CPU core, all CPU cores (`prange`) and the GPU, and prints timings and speed-ups. Run it with `uv run --extra cu12 python extras/monte_carlo_pi.py`; `--help` lists the options. |

## Notebooks

| Notebook      | Link |
| ----------- | ----------- |
| 0.0 Welcome | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/0.0%20Welcome.ipynb)|
| 1.0 CPU GPU Comparison | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/1.0%20CPU%20GPU%20Comparison.ipynb)|
| 2.0 Numba | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/2.0%20Numba.ipynb)|
| 2.1 Numba Lab | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/2.1%20Numba%20lab.ipynb)|
| 2.2 Numba Lab (solution) | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/2.2%20Numba%20lab%20(solution).ipynb)|
| 3.0 Numba Gauss | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/3.0%20Numba%20gauss.ipynb)|
| 3.1 Numba Lab 2 | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/3.1%20Numba%20lab%202.ipynb)|
| 3.2 Numba Lab 2 (solution) | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/3.2%20Numba%20lab%202%20(solution).ipynb)|
| 4.0 pyNVML | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/4.0%20pyNVML.ipynb)|
| 4.1 CUDA Array Interface | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/4.1%20CUDA%20Array%20Interface.ipynb)|
| 5.0 Cupy | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/5.0%20Cupy.ipynb)|
| 5.1 Cupy Lab | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/5.1%20Cupy%20Lab.ipynb)|
| 5.2 Cupy Lab (solution) | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/5.2%20Cupy%20Lab%20(solution).ipynb)|
| 6.0 cuDF | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/6.0%20cuDF.ipynb)|
| 7.0 cuML | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/7.0%20cuML.ipynb)|
| 8.0 Multi-GPU with Dask | [![](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jacobtomlinson/gpu-python-tutorial/blob/main/8.0%20Multi-GPU%20with%20Dask.ipynb)|
