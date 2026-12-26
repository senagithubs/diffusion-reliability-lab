# Diffusion Reliability Lab

A small image-generation service that treats a bad image as an outage, not just a bad result.

A diffusion model can return HTTP 200 on time and still send back a black, noisy or off-prompt image. This project serves [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) behind an API, checks what comes out, compares every new version with the live one before release, and rolls back a version that starts failing.

![Four prompts across five versions](results/samples.jpg)

*Rows, top to bottom: baseline, 2 steps, guidance 7.5, UNet weight noise 0.3, UNet weight noise 1.0.*

## Results

Measured on an Apple M5 laptop with 16 GB of memory (PyTorch on MPS, fp16, 512x512). Each candidate was compared with the baseline on the same 16 prompts x 2 seeds.

| Candidate | Decision | CLIP change (95% CI) | p95 latency, candidate / baseline | Broken images found by pixel checks |
|---|---|---|---|---|
| Same settings (control) | Promote | 0.00 (0.00 to 0.00) | 1.01x | 0 of 32 |
| 2 steps | Reject: too slow | -0.28 (-0.76 to +0.13) | 1.39x | 0 of 32 |
| Guidance 7.5 | Reject: quality and latency | -2.68 (-3.93 to -1.43) | 1.26x | 0 of 32 |
| UNet noise 0.3 | Reject: quality | -10.95 (-12.05 to -9.79) | 0.97x | 0 of 32 |
| UNet noise 1.0 | Reject: quality | -14.84 (-15.94 to -13.67) | 1.09x | 0 of 32 |

**Main finding:** cheap pixel checks were not enough. With heavily damaged UNet weights the images turned into coloured noise (bottom row above), yet all 32 passed the checks for invalid values, flat images and pixel noise. Only the paired CLIP comparison caught it.

**Load** (one device, one generation at a time, up to four requests waiting):

| Clients | Requests | Served | Rejected with 429 | p50 | p95 |
|---|---|---|---|---|---|
| 1 | 20 | 20 | 0 | 0.63 s | 0.71 s |
| 4 | 40 | 40 | 0 | 2.48 s | 2.60 s |
| 12 | 60 | 5 | 55 | 1.99 s | 3.08 s |

Throughput stays near 1.6 images/s, so extra clients only add waiting time. The 12-client run did not retry after a 429, which is why most of it was rejected.

**Rollback drill:** a version that returned only NaN images was made live. Five requests failed, the service went back to the previous version by itself, and the next seven succeeded. No broken image was returned as a success.

Raw numbers are in [`results/`](results).

## How it works

```mermaid
flowchart LR
    R[Request] --> Q{Queue full?}
    Q -- yes --> E1[429]
    Q -- no --> G[Generate] --> C{Pixel checks}
    C -- pass --> S[CLIP score metric] --> P[PNG]
    C -- fail --> T[Retry once, new seed] --> C
    C -- fails again --> E2[502]
    C -. too many failures .-> B[Roll back version]
```

- **Admission control:** a bounded queue rejects early instead of letting latency grow without limit.
- **Output checks:** invalid values, flat images and pixel noise.
- **Automatic rollback:** when more than 30% of the last 20 attempts are bad (10 attempts minimum), the previous version goes live again.
- **Canary gates:** no increase in broken images, p95 latency at most 1.25x, and the lower end of the CLIP confidence interval no worse than -1.0.
- **Metrics:** Prometheus counters and histograms for outcomes, failure reasons, latency, CLIP score and rollbacks, labelled by version.

## Run it

Python 3.11. The two models take about 3 GB.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

hf download stabilityai/sd-turbo --revision b261bac6fd2cf515557d5d0707481eafa0485ec2 \
  --include "*.json" --include "*.txt" --include "LICENSE.md" --include "*fp16.safetensors" --local-dir models/sd-turbo
hf download openai/clip-vit-base-patch32 --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
  --include "*.json" --include "*.txt" --include "pytorch_model.bin" --local-dir models/clip
```

```bash
python -m pytest -q            # no model needed
python -m drl.service          # http://127.0.0.1:8000
curl -X POST localhost:8000/v1/generate -H 'content-type: application/json' \
  -d '{"prompt": "a lighthouse on a cliff at sunset", "seed": 1}' -o out.png
curl localhost:8000/metrics
```

```bash
python -m drl.canary --version two-steps --steps 2 --apply   # goes live only if every gate passes
PYTHONPATH=. python scripts/run_experiments.py               # reproduces results/
```

## Limits

- A personal project on one laptop. It has not served real users.
- There is no content-safety filter, so it must not be exposed publicly as it is.
- CLIP measures agreement with the prompt. It can miss small defects such as malformed hands.
- 32 pairs per candidate is a small sample, and p95 on a laptop is noisy: the baseline's own p95 ranged from 0.61 to 1.15 s between runs. The 1.26x result is close to the gate and could go either way.
- The canary runs offline on fixed prompts, not on a share of live traffic.
- Runtime rollback reacts to pixel checks and errors. A live drop in CLIP score is recorded but does not trigger it.

## Model licences

Powered by Stability AI. SD-Turbo is under the [Stability AI Community License](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md). Model weights are not included in this repository.
