# LM_Dec_Base_RoPE

RoPE - Base family, decoder-only byte-level language model, standardised in the Statera Working Group Language Model library.

## Status

- Verification level: **Benchmarked**
- Failure class: none

## Provenance

- Source repository: (new) lucidrains/x-transformers 2.31.7
- Upstream / license: lucidrains/x-transformers (MIT), pip 2.31.7

## Differences from the source ([Unified] protocol)

- same decoder as xt_alibi; rotary position embedding (as in LLaMA)

All models share one protocol: 256-byte vocabulary, dim 512, 6 layers, 8 heads x 64, Adam 2e-4 with 200 warm-up steps, gradient clip 0.5, bf16 autocast (automatic fp32 fallback). Numbers rank structures under one budget on one GPU (RTX 3070 Ti 8 GB); they do not reproduce paper results.

## Results

- Parameters: 19.16 M
- Causality check: pass (largest change of earlier outputs 0.0e+00)
- Overfit check (4 x 256 bytes): 5.529 -> 0.001 nats, pass
- LM-02 enwik8 (200M tokens): valid 1.411 / test 1.394 bits per byte
- LM-02 enwik8 (200M tokens, seed 2): valid 1.417 / test 1.399 bits per byte
- LM-02 enwik8 (200M tokens, seed 3): valid 1.412 / test 1.393 bits per byte
- LM-02 enwik8 (1B tokens): valid 1.325 / test 1.321 bits per byte
- LM-02 (enwik9, 1B tokens): valid 1.182 / test 1.175 bits per byte
- Peak GPU memory at length 2048 (batch 1): train 366 MB, inference 132 MB
- Peak GPU memory at length 8192 (batch 1): train 1343 MB, inference 427 MB
- LM-05 recall `lm05v3`: 4 pairs @ 512: 0.26 (keys removed 0.23); 4 pairs @ 2048: 0.25 (keys removed 0.29); 16 pairs @ 512: 0.06 (keys removed 0.07); 16 pairs @ 2048: 0.06 (keys removed 0.07)
- LM-05 recall `lm05v3long`: 4 pairs @ 512: 0.26 (keys removed 0.27); 4 pairs @ 2048: 0.25 (keys removed 0.22); 4 pairs @ 8192: 0.25 (keys removed 0.23); 16 pairs @ 512: 0.07 (keys removed 0.07); 16 pairs @ 2048: 0.07 (keys removed 0.07); 16 pairs @ 8192: 0.07 (keys removed 0.06)
- LM-06 memory update `lm06`: @512: latest 0.63, unchanged 0.02, stale 0.01; @2048: latest 0.37, unchanged 0.07, stale 0.05

## Tests

- check: data counts, causality (no look-ahead, outputs use the current byte), parameters
- scaling: peak GPU memory and time vs length 512-8192
- overfit: memorise 4 x 256 bytes below 0.5 nats
- LM-02: enwik8 next-byte prediction (bits per byte)
- LM-05: long-horizon key-value recall with key-removed control (v3: distinct queries)
- LM-06: memory update - latest value vs stale value after a key is reassigned

## Run

```bash
pip install torch==2.5.1 einops numpy x-transformers==2.31.7
python run.py check xt_rope
python run.py lm02 xt_rope      # enwik8 is downloaded to data/ on first use
```
