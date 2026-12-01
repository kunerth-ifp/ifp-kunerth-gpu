# Usage

## 1. Requirements (Ubuntu 22.04 / 24.04)

The steps below assume Ubuntu 22.04. On Ubuntu 24.04, use the `ubuntu2404` repository path in step b.

**a. NVIDIA driver**
```bash
sudo apt update && sudo apt upgrade
sudo ubuntu-drivers install
sudo reboot
nvidia-smi          # should list your GPU
```

**b. CUDA toolkit, compiler and GMP**, from NVIDIA's repository. Ubuntu's own `nvidia-cuda-toolkit` package may be too old.
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install build-essential libgmp-dev cuda-toolkit      # cuda-toolkit only, NOT the "cuda" meta-package (it would replace the driver)
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
nvcc --version
```
OpenMP comes with gcc (`libgomp`).

## 2. Build

```bash
nvcc -O3 -arch=sm_XX -Xcompiler -fopenmp -o ifp_gpu src/ifp_gpu.cu -lgmp -lgomp
```

| GPU generation | Examples | `-arch` |
|---|---|---|
| Turing | RTX 20xx, GTX 16xx | `sm_75` |
| Ampere | RTX 30xx, A100 (`sm_80`) | `sm_86` |
| Ada Lovelace | RTX 40xx, L4 | `sm_89` |
| Blackwell | RTX 50xx | `sm_120` (CUDA 12.8 or later) |

Older cards, such as the GTX 10xx series (`sm_61`), need an older CUDA release (12.x); CUDA 13 no longer targets them.

**CPU emulation** needs no GPU. It is slow, but useful for checking the code:
```bash
g++ -O2 -fopenmp -x c++ -DEMU -o ifp_emu src/ifp_gpu.cu -lgmp
```

## 3. Run

```bash
CELLS=LEG ./ifp_gpu N                # factor one number
CELLS=LEG ./ifp_gpu P Q              # multiply P*Q, then factor the product (a test)
CELLS=LEG ./ifp_gpu numbers.txt      # one number per line (first column)
./ifp_gpu --gen DIGITS COUNT [seed]  # generate and factor random balanced semiprimes
```

**Check that the build works:**
```bash
CELLS=0925 ./ifp_gpu 2312102541724795196730864563594114134123
#  mult =: 20 i =: 593 r =: 9677 ... factor =: 95548751653120197053
CELLS=LEG  ./ifp_gpu 2312102541724795196730864563594114134123
#  mult =: 23 n_ =: 515 m_ =: 484 a =: 30969 ... factor =: 24198144944045349191
```

**Output (LEG):** `mult` is the multiplier; `n_`, `m_` and `a = n_² − m_²` identify the cell; `root` is the root index; `p` is the stage A prime; `j` is the step; then the factor. The `time` line splits the time into cell building, GPU and checks.

**Environment variables:**

| Variable | Meaning | Default |
|---|---|---|
| `CELLS` | `LEG` (recommended), `0925`, or unset (161126) | unset |
| `NMAX` | LEG: largest n | 100 / 200 / 400 / 800 for <29 / <35 / <40 / ≥40 digits |
| `LIM` | 0925: number of cells | tiered (20000 at ≥40 digits) |
| `END` | largest stage A prime | tiered (3000 at ≥40 digits) |
| `JL` | steps j per (cell, prime) | tiered (700 at ≥40 digits) |
| `NSP` | number of stage B sieve primes (9–23) | 15 at ≥40 digits, else 19 |
| `MULTMAX` | multiplier cap | 135000 (LEG/0925) |
| `OMP_NUM_THREADS` | CPU threads | all |

## 4. Benchmarks

```bash
./scripts/run_leg_vs_0925.sh data/set42_100.txt 50
./scripts/run_nmax.sh data/set42_100.txt 100 "0925 LEG:800 LEG:1200 LEG:1600"
```
Both scripts write a CSV and print the mean, geometric mean, median and worst time, plus paired speed-ups. Set `BIN=/path/to/ifp_gpu` if the binary is somewhere else.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| `nvidia-smi`: "couldn't communicate with the NVIDIA driver" | Reboot after installing the driver. If `lsmod` still shows `nouveau`, blacklist it (`/etc/modprobe.d/blacklist-nouveau.conf`), run `sudo update-initramfs -u` and reboot. If Secure Boot is on, enrol the MOK key. |
| `nvcc: command not found` | Add `/usr/local/cuda/bin` to `PATH`. |
| `unsupported GNU version` | Add `-allow-unsupported-compiler`, or use an older gcc with `-ccbin g++-12`. |
| CUDA error mentioning PTX or "driver version is insufficient" | Build for your card only: `-gencode arch=compute_XX,code=sm_XX`, or update the driver. |
| `Permission denied` running a script | `chmod +x scripts/*.sh`, or run it with `bash script.sh`. |
