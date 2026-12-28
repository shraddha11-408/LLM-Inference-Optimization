# LLM inference benchmark: Hugging Face Transformers vs. vLLM on an RTX 4090

How much does an inference engine help when many people use a model at once? This benchmark serves Qwen2.5-7B-Instruct on one RTX 4090 in two ways and measures speed, waiting time and cost.

**Result:** with 64 simultaneous users, vLLM produced **37x more text per second** than answering one request at a time (1,517 vs. 41 tokens/s). The typical wait for the first token fell from 195 seconds to 0.7 seconds.

![Throughput and time to first token for both setups](results/chart.png)

## Results

| Users at once | Setup | Output tokens/s | Median first token | p95 first token | Median time per token | Cost per 1M output tokens |
|---:|---|---:|---:|---:|---:|---:|
| 1 | No engine | 37.9 | 0.06 s | 0.10 s | 25.6 ms | $6.59 |
| 1 | vLLM | **62.5** | 0.06 s | 0.06 s | 15.7 ms | $4.00 |
| 16 | No engine | 39.1 | 48.8 s | 49.4 s | 25.3 ms | $6.40 |
| 16 | vLLM | **723.6** | 0.44 s | 0.73 s | 18.7 ms | $0.35 |
| 64 | No engine | 40.6 | 195.1 s | 203.5 s | 24.2 ms | $6.16 |
| 64 | vLLM | **1,517.2** | 0.74 s | 2.63 s | 36.0 ms | $0.16 |

- **First token** is how long a user waits before the answer starts, including time spent in the queue.
- **Time per token** is the average gap between tokens after the first one.
- **p95** means 95% of requests were at least this fast.
- **Cost** is the $0.90/hour GPU rental divided by output, assuming the GPU stays this busy.

vLLM numbers are the median of 3 runs, whose throughput differed by at most 0.2%. The no-engine setup ran once.

## What the numbers show

- **The gap comes mostly from batching.** With one user, vLLM is only 1.6x faster. With 64 users it is 37x faster, because it works on many requests together, while the no-engine server makes everyone wait in line.
- **There is a trade-off.** Going from 1 to 64 users, vLLM's total output rises 24x, but each user's tokens arrive more slowly (36.0 ms apart instead of 15.7 ms).

## Setup

| | |
|---|---|
| GPU | 1x NVIDIA RTX 4090 (24 GB), rented on RunPod at $0.90/hour |
| Driver | 595.112.13 |
| Model | `Qwen/Qwen2.5-7B-Instruct`, 16-bit |
| No engine | Hugging Face Transformers 5.27.1, one request at a time |
| Engine | vLLM 0.36.0 |
| PyTorch | 2.14.0 |
| Requests | 512 input tokens and 128 output tokens each, random text |
| Requests sent | 20, 64 and 192 for 1, 16 and 64 users |
| Load generator | `vllm bench serve`, used for both setups |

## Run it yourself

You need a machine with one RTX 4090, NVIDIA driver 580 or newer, about 50 GB of disk, and Jupyter. I used a RunPod pod with the PyTorch 2.8.0 template.

1. Open `benchmark.ipynb` in Jupyter on that machine.
2. Set `PRICE_PER_HOUR` in the first code cell to what you pay.
3. Choose **Run > Run All Cells**. The notebook installs vLLM, downloads the model, runs both tests and saves the table and chart.

## Limits

- "No engine" means one request at a time. Transformers can also process requests in batches, which would narrow the gap.
- The prompts are random text with fixed lengths. Real traffic varies, so real numbers will differ.
- This covers one model on one GPU, and measures speed only, not answer quality.

## Files

- `benchmark.ipynb`: the full benchmark, with the outputs from this run
- `results/results.csv`: the table above
- `results/raw/`: output and logs from every run
- `results/hardware.txt`, `results/versions.txt`: GPU details and exact package versions
