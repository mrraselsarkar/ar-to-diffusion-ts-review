# Screening protocol: review of autoregressive, diffusion and foundation models for time series forecasting

You screen bibliographic records for a review of generative and pretrained models that forecast numerical
time series. Each record shows an id, the year, the document type, the venue, the title and the abstract.
About one record in six has no abstract; judge those from the title. Judge every record on its own and use
nothing but the text of the record. Abstracts longer than 2,000 characters are cut at 2,000 characters.

## Decision

**Include** a record when BOTH hold:

1. It reports a study: original research, a conference paper, a book chapter, a preprint, or a review or
   survey.
2. It **forecasts a numerical time series ahead in time**, or reviews such work, with at least one of these
   model types (proposed, adapted, fine-tuned, compared or evaluated):
   - (a) a **diffusion model** in the machine-learning sense: denoising diffusion, score-based models,
     latent diffusion, discrete or masked diffusion, or a diffusion output head;
   - (b) **flow matching**, rectified flow or stochastic interpolants;
   - (c) a **time series foundation model**: a model pretrained on many series or datasets and applied to
     new series zero-shot or with light fine-tuning (for example Chronos, TimesFM, Moirai, Lag-Llama,
     Timer, Time-MoE, Sundial, TimeGPT), including benchmarks and applications of such models;
   - (d) a **pretrained language model** (large or small) that is prompted, adapted or fine-tuned to
     forecast numerical series (for example LLMTime, Time-LLM, GPT4TS).

   Any domain counts: energy, weather and climate (including gridded weather fields), traffic and mobility,
   finance and economics, health, sales and demand, hydrology, industry, or general benchmarks. Univariate,
   multivariate and spatiotemporal series count. Probabilistic and point forecasts count.

**Exclude** otherwise, with ONE reason (take the first that applies):

- `not_study`: not a research paper or review. Examples: editorial, call for papers, proceedings front
  matter, a bare abstract with no study, a table of contents, a dataset or software description alone.
- `not_forecast`: no numerical time series is forecast ahead in time. Examples: imputation alone,
  synthetic time series generation alone, anomaly detection, classification, clustering, representation
  learning without forecasting, physical or chemical diffusion (heat, pollutants, groundwater), the
  diffusion of innovations or Bass diffusion models of adoption, information diffusion in social
  networks, diffusion MRI, image or text generation.
- `other_target`: something is forecast ahead in time, but not a numerical time series in the sense of
  this review. Examples: trajectories or motion of pedestrians, vehicles or human bodies; video frames;
  future events, questions or outcomes answered by a language model (judgmental or event forecasting);
  text, molecules, images, protein structures; clinical outcomes predicted from records without a series
  forecast.
- `other_model`: a numerical time series is forecast, but with none of the model types (a) to (d).
  Examples: GAN, VAE or normalizing-flow forecasters without diffusion or flow matching; transformers,
  LSTMs or graph networks trained on one dataset; transfer learning from one source dataset; "denoising"
  as a preprocessing step (wavelet denoising, denoising autoencoders) before another forecaster;
  "diffusion" as graph diffusion convolution (for example DCRNN) rather than a generative diffusion model;
  "pre-trained" networks fine-tuned from a single related dataset.

When the record is ambiguous but most likely reports such a forecast with one of the model types (a) to (d),
INCLUDE it.

## Coding of included records

- `kind`: `review` for a review, survey, tutorial, position paper or overview; otherwise `primary`.
- `family`: the main model type of the study (for a review, the type it mainly covers). Take the first
  that applies:
  - `diffusion`: (a) above;
  - `flow`: (b) above;
  - `foundation`: (c) above, without diffusion or flow;
  - `llm`: (d) above, without diffusion or flow.
  A diffusion language model used for forecasting counts as `diffusion`. A foundation model with a flow
  head (for example Sundial) counts as `flow`.
- `pretrained`: for `diffusion` and `flow` alone. `true` when the diffusion or flow model is pretrained on
  many datasets, domains or series for zero-shot or few-shot use (a diffusion or flow foundation model);
  `false` when it is trained on one dataset or task at a time. `null` for `foundation` and `llm`.
- `domain`: the main application: `energy`, `weather_climate`, `traffic_mobility`, `finance_economics`,
  `health`, `general` (several domains or standard benchmarks such as ETT, Electricity, Traffic,
  Weather), or `other`.

## Output

For each part file, write ONE output file with one JSON object per line, in the order of the records, and
nothing else in the file. Exactly these keys:

{"id": "W1234567890", "decision": "include", "reason": null, "kind": "primary", "family": "diffusion", "pretrained": false, "domain": "general", "note": ""}
{"id": "W2345678901", "decision": "exclude", "reason": "other_model", "kind": null, "family": null, "pretrained": null, "domain": null, "note": "wavelet denoising plus LSTM"}

- `reason` is null for includes; `kind`, `family`, `pretrained` and `domain` are null for excludes.
- `note`: empty for includes; for excludes at most ten words naming why.
- Every record of the part file must appear exactly once. Copy each id exactly as shown after "###".
