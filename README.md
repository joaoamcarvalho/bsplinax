# Bsplinax

Bsplines in Rn and SO(3)xR3 in jax.

## Installation

Install [Pixi](https://pixi.sh) first if needed:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

On Apple Silicon macOS, use the native CPU environment. From the repository root:

```bash
pixi install
pixi run pre-commit-install
pixi run verify
```

The supported JAX wheel for Apple Silicon macOS is CPU-only. On a Linux x86-64
host with an NVIDIA GPU and a CUDA 13-compatible driver, use the Linux-only
`gpu` environment instead:

```bash
pixi install -e gpu
pixi run -e gpu verify-gpu
```

The GPU install uses the JAX CUDA 13 and PyTorch CUDA 13.0 wheels. It is not
selected by the default macOS install.

Run the tests with `pixi run test`.

## Usage

Check the [examples](./examples) folder.
