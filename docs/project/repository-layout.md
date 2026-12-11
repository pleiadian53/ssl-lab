# Repository layout

The repository follows a use-case-driven research convention. Reusable building blocks live in the library under `src/`. Each application gets a directory under `examples/` with thin driver scripts that put those blocks to real use, which tests whether the abstractions are right while they are being built. Code matures in that direction: from an example, to an application, to a product. Notebooks hold intuition and exploration, and the remote-training infrastructure is kept apart in `ops/`.

| Directory | What it holds |
|---|---|
| [`src/ssllab/`](https://github.com/pleiadian53/ssl-lab/tree/main/src/ssllab) | The library: data adapters, models, objectives, generative components, evaluation |
| [`examples/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples) | One directory per application, with numbered driver scripts and that application's documentation |
| [`docs/`](https://github.com/pleiadian53/ssl-lab/tree/main/docs) | The method series published on this site |
| [`ops/`](https://github.com/pleiadian53/ssl-lab/blob/main/ops/README.md) | Remote GPU training (SkyPilot and RunPod), never imported by the library |
| [`tests/`](https://github.com/pleiadian53/ssl-lab/tree/main/tests) | Unit tests for the library |

## The library, `src/ssllab/`

```
src/ssllab/
  data/        image-proxy, single-cell Perturb-seq and PTB-XL ECG adapters -> modality-agnostic
               token tensors (signal geometry in physical time; a checksummed WFDB reader)
  models/      TinyViT backbone, JEPA encoder/predictor, latent decoder
  jepa/        block masking, EMA target, the assembled JEPA module
  objectives/  prediction loss + VICReg collapse regularizer
  generative/  flow prior (unconditional + conditional with classifier-free guidance),
               NB/ZINB count decoder, condition encoder, CVAE baseline,
               perturbation action operator (+ operator algebra), learned transitions
  action_operator/  context-conditioned latent operators: generator bases, exp(M)
  eval/        collapse diagnostics, linear probe, effect size, calibration and population metrics,
               interaction scores, joint paired bootstrap with max-t intervals, image-grid viz
  embeddings/  one vector per cell from any encoder, with a manifest and a content hash, so a
               pretrained foundation model's embeddings can stand in for ours wherever latents are read
  coadapt.py   joint encoder + decoder training (decoder only, joint, joint with the JEPA anchor)
  anatomy/     step-by-step shape traces of every component, for the architecture viewer
  utils/       seeding, device selection
```

## The applications, `examples/`

```
examples/
  jepa_basics/          01 train JEPA · 02 linear probe
  generative_jepa/      03 decoder · 04 flow prior · 05 sample · 06 eval ·
                        07 conditional flow · 08 sample conditional   (image proxy)
  perturbation_response/  cell-JEPA perturbation pipeline: process Norman ->
                        Stage A pretrain -> count decoder -> conditional flow
                        or action operator -> sample -> effect-size eval
                        (+ CVAE and additive references, ceiling analysis, one scoring
                        script per pre-registered round); action-operator/ develops the
                        operator as its own arm; co-adaptation/ trains the encoder
                        with the stages that read it; foundation-encoder/ swaps in a
                        pretrained single-cell model's embeddings; data-science/ holds
                        runnable explainers for the metrics and the holdout
  ecg_rhythm/           PTB-XL: process -> data card -> labelled-patient subsets -> span-masked
                        JEPA pretraining -> scratch / fine-tune / probe arms -> paired
                        patient-cluster bootstrap -> results page
  ops/                  entry points for the remote-training package
```

The first two directories are the [quickstart](quickstart.md)'s five-step run. The two applied studies each have their own guide: [perturbation response](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/README.md) and [ECG rhythm classification](https://github.com/pleiadian53/ssl-lab/blob/main/examples/ecg_rhythm/README.md).

## Outputs

Every script writes under `output/<experiment>/`, with `checkpoints/`, `samples/`, `reports/` and `logs/` inside, and `output/` is not tracked. Large datasets live outside the repository and are linked into `data/`, whose [README](https://github.com/pleiadian53/ssl-lab/blob/main/data/README.md) explains how, so a clone stays small.
