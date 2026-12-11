# Quickstart

This page gets the code running. It installs the environment, then runs the whole generative stack once on a small image dataset: learn a JEPA representation, check that it is useful, decode it back to data, fit a prior over it and sample new data. The run takes minutes on a laptop CPU and touches every component the larger studies use, so it is the quickest way to confirm an installation works before moving on to the [perturbation](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/README.md) or [ECG](https://github.com/pleiadian53/ssl-lab/blob/main/examples/ecg_rhythm/README.md) studies.

## Install

```bash
git clone https://github.com/pleiadian53/ssl-lab.git
cd ssl-lab
mamba env create -f environment.yml    # or: conda env create -f environment.yml
conda activate ssllab
pip install -e .
```

## Run the stack end to end

Each step reads the previous step's output, so run them in order:

```bash
# 1. learn the representation (prints collapse diagnostics each epoch)
python examples/jepa_basics/01_train_jepa_mnist.py --epochs 5

# 2. confirm the frozen latent is semantically useful
python examples/jepa_basics/02_linear_probe.py

# 3. learn to decode the frozen latent back to pixels
python examples/generative_jepa/03_train_decoder.py --epochs 5

# 4. learn a sampleable prior over the frozen latent
python examples/generative_jepa/04_train_flow_prior.py --epochs 20

# 5. sample z ~ prior, decode -> output/jepa_mnist/samples/samples.png
python examples/generative_jepa/05_sample_and_decode.py
```

What each step shows:

| Step | What it trains or checks | What to look for |
|---|---|---|
| 1 | The JEPA encoder, by predicting the embeddings of masked regions | Collapse diagnostics stay healthy: the embedding keeps many active dimensions |
| 2 | A linear classifier on the frozen latent | Accuracy well above chance with no labels used in pretraining |
| 3 | A decoder from latent back to pixels | Reconstructions in `samples/recon.png` resemble their inputs |
| 4 | A flow prior over the latent | The training loss falls and settles |
| 5 | Sampling from the prior and decoding | `samples/samples.png` holds new images, not copies of training ones |

## Where outputs go

Every script writes under one experiment directory, `output/<experiment>/`:

```
output/jepa_mnist/
  checkpoints/  encoder.pt  decoder.pt  prior.pt
  samples/      samples.png  recon.png
  reports/      jepa_train.json  probe.json
  logs/         train.log
```

All scripts share an `--experiment` name, `jepa_mnist` by default. Pass a new name to keep separate runs side by side.

## Training on a GPU

Models that do not fit a local machine train on remote GPU pods. That infrastructure lives in a separate package, [`ops/`](https://github.com/pleiadian53/ssl-lab/blob/main/ops/README.md) (SkyPilot and RunPod), at the repository root. The library never imports it, and it is used from the root without being installed:

```bash
pip install -e '.[ops]'                      # PyYAML for compute-check and dry-run
python examples/ops/ops_compute_check.py     # local or pod?
python examples/ops/ops_run_pipeline.py --gpu a40 -- \
    python examples/jepa_basics/01_train_jepa_mnist.py --epochs 50   # dry-run
```

On a pod, outputs are written under the network volume, `/runpod-volume/ssl-lab/output/<experiment>/`, and copied back to the local `output/` with the same structure. The whole five-step chain above runs on a pod through [`run_pod_pipeline.sh`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/run_pod_pipeline.sh). The [ops guide](https://github.com/pleiadian53/ssl-lab/blob/main/ops/README.md) covers the full provision, run and fetch workflow.

## Next

- **Run a real study.** The [perturbation pipeline guide](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/running-the-pipeline.md) walks through single-cell perturbation response from raw data to a scored round.
- **Find your way around the code.** The [repository layout](repository-layout.md) says what lives where.
- **Understand the method.** The [Generative JEPA series](../generative_jepa/index.md) explains each component this run exercised.
