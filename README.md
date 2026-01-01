# CUDA Debugging with VS Code (Tesla T4)

This project demonstrates a **practical, VS Code–native workflow** for
debugging CUDA programs on NVIDIA GPUs (specifically **Tesla T4 / sm_75**).

It covers:

- CUDA kernel debugging with **cuda-gdb**
- Illegal memory access detection
- Race condition detection
- Fully automated **compile + debug** and **compile + standards check**
  using **VS Code Tasks and Launch configurations**

![sample screenshot](docs/sample.png)

---

## Environment

- **GPU**: NVIDIA Tesla T4 (compute capability 7.5)
- **CUDA Toolkit**: 12.x
- **Driver**: 550+ (Colab-style / managed environments supported)
- **OS**: Linux
- **Editor**: Visual Studio Code + Nsight VS Code Edition

> ⚠️ PTX is intentionally **not embedded** to avoid driver/toolkit mismatch
> issues in hosted environments (e.g. Colab). All binaries are compiled
> **SASS-only for sm_75**.

---

## Requirements

- NVIDIA GPU (Tesla T4 or compatible)
- CUDA Toolkit installed
- Visual Studio Code
- Nsight Visual Studio Code Edition extension

### Installing extentions:

```bash
code --install-extension NVIDIA.nsight-vscode-edition
code --install-extension ms-vscode.cpptools
```

---

## Project Structure

```

cuda_vscode_debug/
├── app                     # Compiled CUDA binary
├── main.cu                 # Primary CUDA example (shared memory / debugging)
├── sample.cu               # Simple reference kernel
├── illegal_access.cu       # Illegal memory access example
├── race_condition.cu       # Data race example
├── .vscode/
│   ├── tasks.json          # Build & standards check automation
│   └── launch.json         # One-click compile & debug
└── README.md

```

---

## Build Configuration (Key Flags)

All builds use the following configuration:

```

-O0            # Disable optimization (debug-friendly)
-g -G          # Enable device debugging
-lineinfo      # Accurate source mapping
-gencode arch=compute_75,code=sm_75   # Tesla T4 (SASS only, no PTX)

```

This ensures:

- Reliable kernel breakpoints
- Compatibility with managed / Colab-like environments
- Accurate sanitizer reports

---

## Run Modes

### 1. Instant Compile & Debug (Recommended for logic debugging)

**Action**

```

Press F5

```

**What happens**

1. Code is compiled in debug mode
2. `cuda-gdb` is launched
3. Execution breaks on kernel launch

**Use cases**

- Stepping through kernels
- Inspecting shared memory
- Verifying control flow and synchronization

---

### 2. Compile & Standards Check (Correctness Validation)

**Action**

```

Ctrl + Shift + P
→ Run Task
→ CUDA: Standards Check (full)

```

**What happens**

1. Code is compiled once
2. Compute Sanitizer runs:
   - `memcheck` (illegal memory access)
   - `racecheck` (data races)

**Use cases**

- Detecting undefined behavior
- Verifying memory safety
- Enforcing correctness standards

---

## Example Programs

### `main.cu`

- Shared memory usage
- Kernel debugging reference
- Recommended starting point

### `illegal_access.cu`

- Intentional out-of-bounds memory access
- Demonstrates:
  - Undefined behavior
  - Detection via Compute Sanitizer

### `race_condition.cu`

- Intentional write–write race
- Demonstrates:
  - Non-deterministic results
  - Detection and fixes using atomics

### `sample.cu`

- Minimal CUDA example
- Sanity check for environment and toolchain

---

## Debugging Guidance

### Use `cuda-gdb` when:

- Debugging logic
- Inspecting thread/block state
- Verifying synchronization (`__syncthreads()`)

### Use Compute Sanitizer when:

- Hunting illegal memory access
- Detecting race conditions
- Validating correctness

> CUDA debuggers are **not reliable** for memory correctness.
> Compute Sanitizer is the authoritative tool.

---

## Common Pitfalls (Handled by This Setup)

- ❌ Driver/toolkit PTX mismatch
- ❌ Silent out-of-bounds writes
- ❌ Non-deterministic race bugs
- ❌ Over-optimized debug builds
- ❌ Manual build/debug steps

---

## Notes

- Kernel debugging also works inside **Colab notebooks**
- The same binaries and configuration work on:
  - Local Linux machines
  - Cloud VMs
  - Remote-SSH setups

---
