# DeepSeek-V4-Flash-0731 on two DGX Spark boxes

How to serve `deepseek-ai/DeepSeek-V4-Flash-0731` with vLLM across two NVIDIA GB10 (DGX Spark–class) boxes joined by one ConnectX cable, as a local model for a coding agent (OpenCode).

**Result:** an OpenAI-compatible API with a 512K-token context, at 26 tok/s for one request and 71 tok/s total with 8 requests at once, with at least 10 GB of memory left free on each box. It runs as an unprivileged user in rootless Podman.

This is a record of one setup from December 2026, not a supported product. Host names (`spark1`, `spark2`) and IP addresses are examples; replace them with your own.

**Contents:** [1. Requirements](#1-requirements) · [2. Hardware and software](#2-hardware-and-software) · [3. Does it fit?](#3-does-it-fit) · [4. Setup steps](#4-setup-steps) · [5. Daily use](#5-daily-use) · [6. Configuration](#6-configuration) · [7. Test results](#7-test-results) · [8. Problems and lessons](#8-problems-and-lessons) · [9. Decisions](#9-decisions) · [10. Timeline](#10-timeline)

---

## 1. Requirements

| Requirement | Value |
|---|---|
| Model | DeepSeek-V4-Flash-0731, official FP8 release |
| Inference engine | vLLM, from NVIDIA's container |
| Context | 512K tokens |
| Load | one user, several agents and sub-agents at once |
| Memory | keep 10 GB free on each box for other apps |
| Reach | LAN and VPN, API key required |
| Operation | started by hand with start / stop / status scripts |

## 2. Hardware and software

| | `spark1` (box 1) | `spark2` (box 2) |
|---|---|---|
| Model | ASUS GX10 | Acer Veriton GN100 |
| Chip | NVIDIA GB10, 128 GB unified memory (~121 GB visible) | same |
| Role | API server, node rank 0 | worker, node rank 1 |
| ConnectX link A `enp1s0f0np0` | 10.0.10.1/24 | 10.0.10.2/24 |
| ConnectX link B `enP2p1s0f0np0` | 10.0.20.1/24 | 10.0.20.2/24 |

The two ConnectX interfaces are the two PCIe halves of one physical 200G port, joined by one cable.

Final software, the same on both boxes: Ubuntu 24.04, kernel 7.0.0-1027-nvidia, NVIDIA driver 595.112.07, CUDA 13.0, ConnectX firmware 28.50.1002, Podman 4.9, image `nvcr.io/nvidia/vllm:26.11-py3` (vLLM 0.33.0 dev, 27.2 GB).

## 3. Does it fit?

- **Weights.** 304B parameters: 284B in the main model (13B active) plus a 19.8B draft head. The MoE experts are stored as FP4 inside the FP8 checkpoint, so it is **166.9 GB**, about 84 GB per box. A true all-FP8 version (~284 GB) would not fit.
- **Budget per box.** ~121 GB, minus the 10 GB reserve and ~5 GB for the OS, leaves about 106 GB for vLLM. After the weights and working memory, 15–20 GB is left for the KV cache.
- **Context.** The model compresses its history heavily: 21 layers store 1 entry per 4 tokens, 20 layers store 1 per 128, and 2 layers keep only a 128-token window. That is about 3.8 KB per token with an FP8 KV cache, so one full 512K conversation is about 2 GB.
- **Measured.** The KV cache holds 908K tokens, or 1.7 full 512K conversations.

Other checkpoints considered:

| Repo | Weights | Verdict |
|---|---|---|
| `deepseek-ai/DeepSeek-V4-Flash` | 159.6 GB, FP8 | April release, replaced by 0731 |
| `deepseek-ai/DeepSeek-V4-Flash-DSpark` | 166.9 GB, FP8 | Not needed: 0731 already contains the DSpark draft head |
| `nvidia/DeepSeek-V4-Flash-NVFP4` | 168.3 GB, NVFP4 | Fallback, not needed |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 510.3 GB | Too big for two boxes |

## 4. Setup steps

Steps 1–3 need an admin account. The rest runs as the unprivileged user `brains`. The scripts assume that user name and `/home/brains`; for another user, change the paths in `scripts/dsv4.conf`.

### 4.1 Update both boxes first

Bring both boxes to the same kernel, driver and firmware, then reboot. This matters more than any vLLM setting (see [section 8](#8-problems-and-lessons)).

```bash
sudo apt-get update && sudo apt-get dist-upgrade
sudo fwupdmgr refresh && sudo fwupdmgr update
sudo reboot
```

### 4.2 Connect the boxes

Choose two address ranges that nothing else on the boxes uses (Wi-Fi, VM bridges, containers, VPN). The script sets fixed IPs with NetworkManager: MTU 9000 and no gateway.

```bash
# on spark1
sudo scripts/setup-connectx.sh 10.0.10.1/24 10.0.20.1/24
# on spark2
sudo scripts/setup-connectx.sh 10.0.10.2/24 10.0.20.2/24
```

Test each link. Expect about **109 Gb/s per link**:

```bash
ping -M do -s 8972 10.0.10.2                          # 9000-byte packets get through
ib_write_bw -d rocep1s0f0 -x 3 -s 1048576 -D 5        # on spark2 (server)
ib_write_bw -d rocep1s0f0 -x 3 -s 1048576 -D 5 10.0.10.2   # on spark1 (client)
```

Link B is the same with `roceP2p1s0f0` and `10.0.20.2`.

### 4.3 Create the user and set up rootless Podman (both boxes)

```bash
sudo apt-get install -y podman uidmap crun passt slirp4netns fuse-overlayfs
sudo adduser --disabled-password brains     # no sudo, docker or libvirt group
sudo loginctl enable-linger brains          # containers survive logout

# GPU access: Podman 4.9 cannot read NVIDIA's CDI 0.7 file, so write a compatible copy
sudo install -m 755 scripts/podman-cdi-compat /usr/local/sbin/
sudo mkdir -p /etc/systemd/system/nvidia-cdi-refresh.service.d
printf '[Service]\nExecStartPost=-/usr/local/sbin/podman-cdi-compat\n' |
  sudo tee /etc/systemd/system/nvidia-cdi-refresh.service.d/podman-compat.conf
sudo systemctl daemon-reload && sudo systemctl restart nvidia-cdi-refresh
```

Then give `brains` on `spark1` passwordless SSH to `brains` on `spark2`, with its own key.

**Why Podman:** membership of the `docker` group is equivalent to root. Rootless Podman runs the same image as a normal user, and `--network host` still gives it the real ConnectX interfaces.

### 4.4 Download the model and the image

```bash
# On spark1
python3 -m venv ~/llm/hfenv && ~/llm/hfenv/bin/pip install "huggingface_hub[hf_xet]"
~/llm/hfenv/bin/hf download deepseek-ai/DeepSeek-V4-Flash-0731 \
    --revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062 \
    --local-dir ~/models/DeepSeek-V4-Flash-0731

# Copy to spark2 over ConnectX (~15 min, much faster than a second download)
ssh brains@10.0.10.2 mkdir -p models
rsync -a --info=progress2 --exclude .cache -e "ssh -c aes128-gcm@openssh.com" \
    ~/models/DeepSeek-V4-Flash-0731/ brains@10.0.10.2:models/DeepSeek-V4-Flash-0731/

# On both boxes
podman pull nvcr.io/nvidia/vllm:26.11-py3
```

Check: 74 files, 166,898,661,074 bytes on each box. The model isn't gated, so no Hugging Face token is needed; setting `HF_TOKEN` avoids rate limits.

### 4.5 Set your own addresses

Create `scripts/dsv4.local.conf` on `spark1`. It overrides `dsv4.conf` and is git-ignored, so the template is committed instead: start from `scripts/dsv4.local.conf.example`, which documents every overridable setting, and fill in your real values.

```bash
cp scripts/dsv4.local.conf.example scripts/dsv4.local.conf
# then edit dsv4.local.conf:
HEAD_CX_IP=10.0.10.1        # spark1, ConnectX link A
WORKER_SSH=brains@spark2    # how spark1 reaches spark2 (host name or IP)
```

`start.sh` derives the worker's link address by replacing the last number of `HEAD_CX_IP` with 2.

### 4.6 Start and test

```bash
cd scripts
./start.sh          # creates ~/llm/api-key on first run
./status.sh -w      # wait for "API healthy", about 6–13 min
./bench.py all
```

### 4.7 Connect the coding agent

Any OpenAI-compatible client works: base URL `http://spark1:8000/v1`, model `deepseek-v4-flash`, and the key from `~/llm/api-key`. In OpenCode, add it as a provider in `~/.config/opencode/opencode.json`. This setup names the provider `dgx-spark`, so the model is `dgx-spark/deepseek-v4-flash`.

The server listens on all interfaces over plain HTTP. Keep it on a trusted LAN or VPN, not on the open internet.

## 5. Daily use

Run on `spark1` as `brains`:

| Script | What it does |
|---|---|
| `start.sh [tp\|pp]` | Drops cached model files on both boxes, starts the worker over SSH, then the API server. Both containers are named `dsv4` |
| `stop.sh` | Removes the `dsv4` container on both boxes |
| `status.sh` | One snapshot: containers, memory (warns below 10 GB), GPU, API health, requests, KV cache use, prefix cache hits |
| `status.sh -w [N]` | Live view, refreshed every N s, with tok/s |
| `status.sh -l` | Follows the server log |
| `bench.py speed\|tools\|parallel\|long N\|all` | Speed, tool-call, parallel and long-context tests |
| `dsv4.conf` / `dsv4.local.conf` / `dsv4.local.conf.example` | Settings / your private overrides / template to copy on a fresh box |
| `setup-connectx.sh` | One-time ConnectX IP setup (admin) |
| `podman-cdi-compat` | GPU spec converter for Podman 4.9 (admin) |

To change a setting, edit the config and run `./stop.sh && ./start.sh`.

`scripts/docker-original/` holds the first version, which used Docker. It needs `docker` group membership and passwordless `sudo` on both boxes, and is kept for reference.

## 6. Configuration

| Setting | Value |
|---|---|
| Split | tensor parallel 2 (one GPU per box); vLLM's own multi-node mode (`--nnodes 2`, mp backend), no Ray |
| Link | NCCL over RDMA on both links (`rocep1s0f0`, `roceP2p1s0f0`, GID index 3) |
| Context | `--max-model-len 524288` |
| Memory | `--gpu-memory-utilization 0.78` |
| KV cache | `auto`, which selects `fp8_ds_mla` |
| Load | `--max-num-seqs 8`, `--max-num-batched-tokens 8192`, prefix caching on |
| API | `0.0.0.0:8000`, API key, tool-call and reasoning parsers `deepseek_v4` |
| Speculative decoding | off |

## 7. Test results

Measured on 2026-12-21 with `scripts/bench.py`. PP splits the model by layers (pipeline parallel); TP splits each layer (tensor parallel).

| Test | PP, slow link | TP, slow link | TP, link fixed | **TP, both boxes updated (final)** |
|---|---|---|---|---|
| Memory utilization | 0.80 | 0.78 | 0.78 | 0.78 |
| KV cache (tokens) | 1,263,630 | 730,279 | 915,071 | **908,165** |
| One request | 13.9 tok/s | 18.4 tok/s | 18.4 tok/s | **26.1 tok/s** |
| 8 requests at once, total | 35.8 tok/s | 48.1 tok/s | 48.5 tok/s | **71.2 tok/s** |
| 32K prompt to first token | 26.7 s | 29.9 s | 25.8 s | **15.0 s** |
| 128K prompt to first token | 92.7 s | 125 s | 106.9 s | **60.6 s** |
| 500K prompt to first token | – | – | 688.5 s | not rerun |
| Memory free after tests (`spark1` / `spark2`) | 11 / 15 GB | 15 / 16 GB | 12 / 13 GB | **12 / 14 GB** |

Tool calling worked in every configuration, and the model found the code hidden in every long prompt.

After the move from Docker to rootless Podman (2026-12-25): 25.6 tok/s for one request, 74.7 tok/s total for 8, 15 / 18 GB free. No meaningful speed cost.

### Speculative decoding (DSpark)

The checkpoint includes a DSpark draft head. vLLM's `mtp` method fails to load it (`KeyError`); method `dspark` works, but needs memory utilization 0.80 for a 512K request to fit.

| Test | Off (0.78) | On (0.80, 5 draft tokens) |
|---|---|---|
| KV cache | 908K tokens | 579K tokens |
| Writing C++, 1 request | 25.7 tok/s | **31.9 tok/s (+24%)** |
| Writing C++, 4 at once, total | 58.1 tok/s | 57.4 tok/s |
| `bench.py`, 8 at once, total | 71.2 tok/s | 61.2 tok/s (−14%) |
| 128K prompt to first token | 60.6 s | **150.0 s (2.5× slower)** |

It stays off, because agents send long prompts in parallel. To turn it on: `SPEC_METHOD=dspark` and `GPU_MEM_UTIL=0.80`.

## 8. Problems and lessons

- **ConnectX stuck at ~13 Gb/s per link.** An RDMA loopback test (`ib_write_bw` to the box itself) gave 13 Gb/s on the ASUS box and 106 on the Acer, which cleared the cable and the link. PCIe settings, memory fragmentation, IOMMU mode and a NIC power cycle made no difference. Updating the ASUS firmware (EC, SoC, USB-C PD) and kernel, then rebooting, fixed it: 109 Gb/s per link, 196 Gb/s on both.
- **One old driver slows both boxes.** Tensor parallel runs them in lockstep. Updating the worker (driver 580 → 595, plus kernel and firmware) gave +42% for one request, +47% for 8, and about 1.8× faster prompt reading.
- **Don't install Ubuntu's `docker.io` on DGX OS.** It replaces NVIDIA's `docker-ce` and leaves Docker broken. To repair it, remove `docker.io containerd docker-buildx docker-compose-v2`, then install `docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nv-docker-options`.
- **New group membership not showing up:** a shared SSH connection (ControlMaster) keeps the old groups. Close it and reconnect.
- **No Ray in NVIDIA's vLLM image.** vLLM's `--nnodes` / `--node-rank` / `--master-addr` mode doesn't need it.
- **Unified memory:** cached model files count against what vLLM can use, so `start.sh` drops them from the page cache first. This needs no root.
- **Container fails with "unresolvable CDI devices":** run `sudo systemctl restart nvidia-cdi-refresh`.
- **OpenCode looks stuck:** usually the model is writing a large file in one tool call, about 3 min per 500 lines. Ask it to keep files small and to edit parts instead of rewriting.
- **`opencode run` hangs in a script:** close its input with `< /dev/null`.
- **Long prompts are slow the first time:** about 1 min per 128K tokens. Prefix caching avoids re-reading the shared part later.
- **Need more free memory?** Lower `GPU_MEM_UTIL` to 0.76. This frees about 2–3 GB per box and costs some context room.

## 9. Decisions

Comments in the scripts refer to these numbers.

| # | Decision | Why |
|---|---|---|
| D1 | Model: `deepseek-ai/DeepSeek-V4-Flash-0731` | Official release; 167 GB fits on two boxes |
| D2 | Fallback: `nvidia/DeepSeek-V4-Flash-NVFP4` | In case vLLM on GB10 could not load the FP8/FP4 format. Not needed |
| D3 | Keep 10 GB free on each box | Other apps run there |
| D4 | `spark1` serves the API, `spark2` is the worker | `spark1` has more free disk |
| D5 | NVIDIA's `docker-ce`, not Ubuntu's `docker.io` | It is what DGX OS ships. Replaced by Podman on 2026-12-25 |
| D6 | Run vLLM from NVIDIA's container | It includes builds for the GB10 chip |
| D7 | Each box has its own copy of the model | Both nodes load from local disk |
| D8 | Administer the worker over SSH from `spark1` | One place to work from |
| D9 | The ConnectX link must not share a range with the LAN or VM bridges | Avoids routing conflicts |
| D10 | Two private /24 networks, fixed IPs, MTU 9000, no gateway | One per ConnectX interface |
| D11 | OpenAI-compatible API with tool-call and reasoning parsers | What OpenCode uses |
| D12 | 512K context | Fits the memory budget |
| D13 | 8 parallel requests, prefix caching on | Sub-agents share long common prompts |
| D14 | Listen on all interfaces, port 8000, API key required | Reachable from LAN and VPN |
| D15 | Started by hand, no system service | Manual control |
| D16 | vLLM's own multi-node mode, no Ray | Ray isn't in the image |
| D17 | Tensor parallel, memory utilization 0.78 | Faster than pipeline parallel for writing and parallel load; 0.80 left too little margin |
| D18 | Speculative decoding off | Long prompts 2.5× slower, no gain in parallel |

## 10. Timeline

| Date | Work |
|---|---|
| 2026-12-20 | Decisions made; Docker repaired on `spark2`; ConnectX configured; slow link found; image and model downloaded (~3.5 h over Wi-Fi) |
| 2026-12-21 | Model copied to `spark2`; first launch; PP and TP compared; both boxes updated, which fixed the link and raised speed; DSpark tested; OpenCode connected |
| 2026-12-25 | Moved to the unprivileged user `brains` and rootless Podman; retested; documentation merged into this file |
