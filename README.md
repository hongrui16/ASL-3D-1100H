# ASL-3D-1100H

Code and checkpoints for **Understanding and Generating American Sign Language with 1,100 Hours of 3D Motion**.

[3D ASL corpus](https://huggingface.co/datasets/HenryH101/fused) · [Generation weights](https://huggingface.co/datasets/HenryH101/fused/tree/main/generators) · [3D-to-English translator](https://huggingface.co/datasets/HenryH101/fused/tree/main/translator)

How much of an English sentence can a translator recover from generated ASL motion?
We compare a parallel decoder and an autoregressive decoder with recordings of signers.
Both generators take an English caption and a duration. The outputs are experimental
baselines and can miss essential distinctions in meaning.

## Generate a motion

Use Python 3.10 or 3.11 with PyTorch. The commands below run from the repository root.
We tested with Python 3.10, PyTorch 2.8 and Transformers 4.57.

```bash
python -m pip install -r requirements.txt
python -m asl3d.generate --model autoregressive \
    --text "How do you tell them?" --frames 100 --output how.npy
```

This downloads the requested generator and the frozen T5-base encoder.
Use `--model parallel` for the other baseline. With local files, replace
`--model autoregressive` with `--checkpoint path/to/autoregressive.safetensors`
and supply `--t5-dir path/to/t5-base` for offline use. The local T5 directory
must include the safetensors weights, config and tokenizer.

| Model | Text conditioning and decoding | Selected step |
| --- | --- | ---: |
| [Parallel](https://huggingface.co/datasets/HenryH101/fused/resolve/main/generators/parallel.safetensors) | One learned query per frame, decoded together | 80,000 |
| [Autoregressive](https://huggingface.co/datasets/HenryH101/fused/resolve/main/generators/autoregressive.safetensors) | Start at the training mean and feed back predicted poses | 160,000 |

### Output format

`how.npy` is a float32 array of shape `(100, 322)`. At 25 frames per second,
100 frames represent four seconds. The maximum is 1,024 frames. The files
contain unstandardized motion features that the released translator can read directly.
They omit global orientation and body shape. The rotation channels give the first
two columns of each joint rotation matrix, concatenated in column order.

| Columns (Python slices) | SMPL-X features |
| --- | --- |
| `0:126` | 21 body joints |
| `126:216` | 15 left hand joints |
| `216:306` | 15 right hand joints |
| `306:312` | Jaw |
| `312:322` | 10 expression coefficients |

## Read motion back into English

```bash
python -m asl3d.download --data data --parts translator
python - <<'PY'
import numpy as np
from asl3d.translator import Translator

reader = Translator.load("data/translator")
motion = np.load("how.npy", allow_pickle=False)
print(reader.translate([motion]))
print(reader.score([motion], ["How do you tell them?", "When do you tell them?"]))
PY
```

The scores are summed log probabilities in candidate order. A larger value means
the translator prefers that sentence. These measurements describe one fixed
translator's preferences. They do not establish how a human signer would interpret a motion.

## Reproduce the 41 natural caption contrasts

The index download combines the public 3D splits with the five English caption
files from [MoGloss](https://huggingface.co/datasets/HenryH101/MoGloss/tree/main/metadata).
The generated conditions need no recorded motion files. For the recorded condition,
`--stream` reads about 178 MB of selected motion from the public archives.
Omit it if you already downloaded the full motion corpus.

```bash
python -m asl3d.download --data data --parts index translator
python -m asl3d.contrast --data data --source recorded --stream --output recorded.json
python -m asl3d.contrast --data data --source parallel --output parallel.json
python -m asl3d.contrast --data data --source autoregressive --output ar.json
```

We select caption pairs that differ at one word position. Every sequence is 100
frames long. For each motion, the translator scores captions A and B. Let
`d = log p(A | motion) - log p(B | motion)`. Joint matching succeeds when
`d(A motion) > d(B motion)`. Both individual choices are correct only when
`d(A motion) > 0 > d(B motion)`.

| Motion | Correct joint matches | Both individual choices correct |
| --- | ---: | ---: |
| Recorded | 39 / 41 | 26 / 41 |
| Parallel | 29 / 41 | 2 / 41 |
| Autoregressive | 33 / 41 | 9 / 41 |

For example, the autoregressive outputs for *How do you tell them?* and
*When do you tell them?* give log odds of 8.08 and 4.21. The ordering is correct,
but the translator chooses *how* twice. The JSON files contain both release IDs
and both log odds for every pair. These results use the published weights on CUDA.
Floating-point differences can accumulate during autoregressive decoding on other devices.

## Generate a test set

```bash
python -m asl3d.download --data data --parts index
python -m asl3d.generate --model parallel --test-data data \
    --corpus how2sign --limit 3 --output outputs/how2sign
```

Each output takes its duration from the corresponding recording, capped at 1,024 frames.
The filename is the release ID followed by `.npy`. Omit `--limit` and `--corpus` to process
all 10,455 test examples. Choose fresh output paths to keep earlier results.

## Train the generators

The full archive download is about **114 GB**. The 472,247 training clips cover
YouTube-ASL, the ASL portion of YouTube-SL-25, ASL STEM Wiki, OpenASL and How2Sign.
For a smaller run, add `--corpus how2sign` to both download and training commands.

```bash
python -m asl3d.download --data data --parts index motions
python -m asl3d.train --data data --model parallel --output runs/parallel
python -m asl3d.train --data data --model autoregressive --output runs/ar
```

| Setting | Parallel | Autoregressive |
| --- | ---: | ---: |
| Peak learning rate | 0.0002 | 0.0001 |
| Warm-up steps | 2,000 | 5,000 |
| Input noise standard deviation | 0 | 0.2 |
| Steps | 200,000 | 200,000 |
| Batch size | 64 | 64 |

Both models use an eight-layer Transformer decoder with width 512 and eight heads.
The T5-base encoder stays frozen and uses up to 64 text tokens. The objective is
masked MSE on standardized motion. Checkpoint selection uses validation loss on
1,849 clips. AR validation uses teacher forcing, while generation runs freely.

Training writes `best.safetensors` for inference and `last.pt` for local
optimizer recovery with `--resume`. The released training loader buckets clips
by the frame counts in the public index. The original runs used caption durations
for bucketing, so a new run can have a different batch order. Use the published
weights to reproduce the reported evaluations.

The loader joins each `release_id` to its MoGloss `setting_b.caption`.
One training ID, `stem__8398_0_8`, has the same caption under
`stem__1125701571640707-8398_0_8`. Only its caption lookup uses this alias.

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests run offline with small random encoders and synthetic clips.
The release revisions and generator checksums are in [asl3d/hub.py](asl3d/hub.py).
