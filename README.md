# Bsplinax

B-spline basis functions and movement primitives in Rn, implemented in PyTorch.

## Installation

Install [Pixi](https://pixi.sh) first if needed:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

From the repository root:

```bash
pixi install
pixi run pre-commit-install
pixi run verify
```

On a Linux x86-64 host with an NVIDIA GPU and a CUDA 13-compatible driver, use
the Linux-only `gpu` environment instead:

```bash
pixi install -e gpu
pixi run -e gpu verify-gpu
```

The GPU install uses the PyTorch CUDA 13.0 wheels. It is not selected by the
default install.

Run the tests with `pixi run test`.

## Usage

Check the [examples](./examples) folder.
