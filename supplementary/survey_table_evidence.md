# Evidence for Table `tab:surveys` (comparison with existing surveys)

Method: full texts were downloaded from arXiv (generic client, no login) and searched for the terms diffusion, flow matching, rectified flow, pretrain, foundation, PRISMA, systematic, search strategy, CRPS, energy score, calibration, autoregressive; hits were read in context. Symbols: check = own section or main subject; circle = brief treatment (a paragraph, one named model, an outlook remark); dash = nothing found in abstract, headings or body. Columns: (1) autoregressive or language-model foundation models for time series; (2) diffusion for forecasting; (3) flow matching; (4) pretrained diffusion or flow models; (5) type of generation (autoregressive vs hybrid vs full-window) as a design axis; (6) systematic search with reported flow; (7) appraisal of evaluation practice (calibration, joint scores).

Limits: the texts read are the arXiv versions. Published versions (IJCAI, KDD, ICML, FITEE, Information Fusion, ACM CSUR, TMLR) were not read except where noted, so wording may differ. Column 6 was judged "dash" for every survey because none contains PRISMA, a search string, database counts or inclusion criteria in the text (searched for "PRISMA", "systematic review", "search strateg", "inclusion", "selection criteria", "literature search": no relevant hits). No cell was left unverifiable, but cells for Ye et al. and Yang et al. rest on arXiv versions (Ye v4, Yang v-latest) that may differ from the published article.

## Zhang et al. 2024 (zhang2024llmts), https://arxiv.org/abs/2402.01801
- (1) check: abstract/taxonomy on LLMs for time series (direct prompting, quantization, alignment, vision bridge, tools).
- (2) dash: the word "diffusion" occurs twice, once in a cited traffic-simulation work that pairs an LLM with a diffusion model and once in a reference title. No diffusion forecaster is reviewed.
- (3)-(7) dash: no hits for flow matching, PRISMA, CRPS, calibration.

## Liang et al. 2024 (liang2024fmsurvey), https://arxiv.org/abs/2403.14735
- (1) check: survey of foundation models (pre-training, adaptation) for time series.
- (2) circle: Section 1 "the proposed taxonomy highlights three primary categories: Transformer-based, non-Transformer-based, and diffusion-based models. ... Diffusion-based models, a novel addition". Diffusion-based branch of the taxonomy lists TimeGrad, D3VAE, TransFusion, ScoreGrad, TimeDiff, DiffTime and others.
- (4) dash: the diffusion models listed are single-dataset forecasters; none is described as pretrained on many datasets.
- (5) dash: diffusion is an architecture class, not the type of generation.
- (3), (6), (7) dash: no hits for flow matching, PRISMA, CRPS, calibration.

## Jin et al. 2024 (jin2024position), https://arxiv.org/abs/2402.02713
- (1) check: position paper on LLMs for time series analysis.
- (2)-(7) dash: zero hits for "diffusion", flow matching, calibration, CRPS.

## Ye et al. (bib: 2027, Information Fusion 137, 104601; arXiv 2405.02358 v4) (ye2026empowering)
- (1) check: taxonomy by pretraining modality (time series, language, vision).
- (2) circle and (4) circle: one sentence "TimeDiT [69] replaces autoregressive generation with a diffusion-based paradigm, addressing the limitations of conventional TSFMs in modeling complex distributions" and an outlook line "emerging paradigms such as diffusion models for uncertainty-aware generation [69]". Seven hits for "diffusion" in total, including references.
- (3), (5), (6), (7) dash: no flow matching, no evaluation appraisal; "systematic" is used only for the taxonomy and one reference title.

## Lin et al. 2024 (lin2023survey), https://arxiv.org/abs/2305.00624
- (2) check: abstract "we primarily focus on diffusion-based methods for time series forecasting, imputation, and generation, and present them respectively in three individual sections".
- (1), (3)-(7) dash: no foundation-model content ("foundation" 0 hits; "pre-train" 3 hits are a pre-trained encoder inside one method); no flow matching, CRPS or calibration hits. Abstract mentions no pretrained models.

## Meijer and Chen 2024 (meijer2024rise), https://arxiv.org/abs/2401.03006
- (2) check: analysis of 11 diffusion forecasting implementations.
- (5) circle: Table 1 has an "AR" column separating "Autoregressive" from "Generated at Once (Non-AR)"; text notes TimeGrad-type forecasting "is again autoregressive which causes errors to accumulate over the time horizon". No hybrid vs full-window taxonomy and no foundation models.
- (7) dash: CRPS, CRPS-sum and energy score are defined as metrics and comparisons "utilizing the metrics CRPSsum or MSE" are noted, but no appraisal of calibration or joint scoring practice ("calibrat" 0 hits).
- (1), (3), (4), (6) dash: "foundation" hits are "foundational works" (Ho, Song) and SSMs in foundation models (one remark); no pretrain hits; abstract mentions no pretrained models.

## Yang et al. 2026 (yang2024survey; bib year 2026, ACM CSUR), https://arxiv.org/abs/2404.18886
- (2) check: diffusion models for time series and spatio-temporal data, with forecasting as a task.
- (3) circle: "Techniques like alpha-blending and Rectified Flow [2, 156] explore ODE creation between distributions" (Data Bridging) and an outlook item "consistency models, and rectified flows [9, 225]". Flow matching proper: not named.
- (4) circle: introduction "diffusion models often serve as generative FMs alongside LLMs"; outlook "advancing toward foundation models for heterogeneous temporal modalities". No pretrained diffusion forecaster reviewed. Abstract mentions no pretrained models.
- (1), (5), (6), (7) dash: autoregressive appears as a model-family remark (TimeGrad, TimeDiff); no calibration or CRPS hits.

## Su et al. 2025 (su2025survey), https://arxiv.org/abs/2507.14507
- (2) check: abstract on diffusion models for TSF with a taxonomy by conditioning source and integration.
- (4) circle: abstract and Section 2 "foundation diffusion models" means DDPM, DDIM and guidance; the only pretrained-generalist content is Section 8.1 "Foundation diffusion models for universal TSF: A foundation diffusion model for time series pretrains a generative prior on heterogeneous corpora ..." (future direction).
- (7) circle: Section 6 lists metrics (CRPS etc.); Section 7 "Many studies prioritize point metrics and a small set of probabilistic scores while omitting diagnostics that reveal horizon wise calibration, tail risk, conditional coverage" and "Calibration practice often centers on aggregate scores such as CRPS and underreports ... dependence across variables"; "Benchmark coverage often concentrates on a limited set of datasets". No count over a defined set of studies, hence circle.
- (1), (3), (5), (6) dash: no flow matching hits; one remark "non-autoregressive denoising over the full horizon" in a description of a conditioning module.

## Li et al. 2025 (li2025dlmsurvey), https://arxiv.org/abs/2508.10875 and Yu et al. 2025 (yu2025dllmsurvey), https://arxiv.org/abs/2506.13759
- All cells dash for time series forecasting: zero hits for "time series", "time-series" and "forecast" in either text. Both treat language (and multimodal) models and the autoregressive vs diffusion contrast for text only; flow matching appears only in a language context.

## Chen and Wang 2026 (chen2026varreview), https://arxiv.org/abs/2607.14279 (v of 14 Nov 2026)
- (1) check: Section 4 "Foundation models and zero-shot forecasting" (Chronos, TimesFM, Moirai, Lag-Llama, TimeGPT).
- (2) check: Section 5 "Diffusion and generative forecasting" (5.1 to 5.3).
- (3) circle: Section 5.1 "flow matching [48], which replaces the noising chain with a learned velocity field", plus "rectified flow [51]"; background, no flow-matching forecaster reviewed.
- (4) circle: end of Section 4 "Recent work combines pretrained backbones with generative output heads based on flow matching or diffusion"; Section 5.2 end "The broader trajectory is to place such generative heads on top of pretrained backbones". No pretrained diffusion model is named.
- (5) check: Figure 7 "Autoregressive versus whole-segment generation"; Section 5.2 contrasts autoregressive diffusion (TimeGrad) with whole-segment (CSDI-type, TimeDiff). Hybrid is covered as autoregressive diffusion.
- (7) circle: Section 5.3 "Evaluation and synthesis" defines CRPS and the energy score ("Proper joint scores should be complemented by coverage ...", "A cloud of simulated paths demonstrates the fitted model's uncertainty representation, not calibration"); this is guidance, not a count of how published diffusion forecasters were evaluated.
- (6) dash: no search protocol.
- Note: the abstract and the intro paragraph's description of this survey stay correct, but the survey is closer to this review than the other diffusion surveys on columns (5) and (7).

## Besher et al. 2026 (besher2026beyond), https://arxiv.org/abs/2609.13345 (TMLR 11/2026)
- (1) check: Section 5 "Time series foundation models", 5.1 sequence models (Chronos), mixtures (Moirai), parametric (Lag-Llama), quantile (TimesFM, TiRex, Chronos-2).
- (2) check: model-intrinsic generative models; TimeGrad described ("first application of DDPMs to probabilistic forecasting"), SDE variants, TimeDiff.
- (3) circle and (4) circle: Section 5.1 "Generative models ... Sundial is a flow-matching-based generative time-series foundation model" (Fig. 8 "Flow matching generative sampling"); Sundial is the one pretrained flow model discussed.
- (5) dash: generation mechanism is a classification of probabilistic output, not autoregressive vs hybrid vs full-window.
- (7) circle: energy score and variogram score are defined and an empirical study compares calibration and sharpness ("Calibration, sharpness, predictive accuracy, and computational efficiency can lead to substantially different model preferences"); no appraisal of published evaluation practice.
- (6) dash: "systematic" occurs for the cross-paradigm comparison and a reference title; no search protocol.

## This review
- All check: Sections `sec:models` (autoregressive, diffusion and flow foundation models), `sec:generation` and `sec:views` (type of generation, time-noise plane), `sec:evaluation` (appraisal of 28 diffusion forecasters, calibration and joint proper scores, reporting checklist), `sec:method` and Fig. `fig:prisma` (PRISMA 2020 flow).

## Bibliography notes (not edited)
- `ye2026empowering`: year field 2027 (volume 137) while the DOI is 10.1016/j.inffus.2026.104601; the table uses 2027 to match the bib.
- Key years differ from bib years for `lin2023survey` (2024) and `yang2024survey` (2026); the table uses bib years.

## Surveys added later (full text read as arXiv HTML)

## Kottapalli et al. 2025 (kottapalli2025survey), https://arxiv.org/abs/2504.04011 (arXiv HTML, v1; preprint, dagger)
Sections: 1 Introduction (1.1 to 1.3); 2 Background (2.1 to 2.4); 3 Taxonomy; 4 Methodology (4.1 Model Architecture with 4.1.4 Decoder-only and 4.1.5 Adapting LLM; 4.2 to 4.6, including 4.5 Probabilistic vs. Non-Probabilistic Models); 5 Issues; 6 Conclusion.
- (1) check: Section 4.1.4 "Decoder-only" (Timer-XL, Time-MoE, Toto, Timer, TimesFM, Lag-Llama) and 4.1.5 "Adapting LLM" (Chronos, AutoTimes, LLMTime, TIME-LLM, FPT); also Section 2.4. Main subject.
- (2) circle: the only diffusion statement in the body is in Section 5 "Issues", in the discussion of MOIRAI: "explore latent diffusion architectures as a potential enhancement". The one other hit is a reference title ("Combining ARIMA and Diffusion Models", References). No diffusion forecaster is reviewed, so the circle rests on a single outlook remark, which matches the stated circle rule. The cell in Table 1 (circle) is supported.
- (3) dash: no hit for flow matching. (4) dash: no pretrained diffusion or flow model. (5) dash: the taxonomy axes are architecture, patching, objective, univariate or multivariate, probabilistic or not, and scale (Section 4); type of generation is not an axis. (6) dash: no search method, PRISMA or counts in any section (Section 3 only notes that earlier surveys exist). (7) dash: Section 5 has brief remarks on validation sets and tuning, no appraisal of evaluation practice, calibration or joint scores.
- Result: the Table 1 row (check, circle, dash x5) is supported. No change.

## Xie et al. 2026 (xie2026posttraining), https://arxiv.org/abs/2607.20002 (arXiv HTML, v4; TMLR)
Sections: 1 Introduction (paragraph "Scope and methodology"); 2 Background ("Operational scope"); 3 Taxonomy of TSFM post-training methods; 4 Parameter adaptation; 5 Context augmentation; 6 Model composition; 7 Output processing and uncertainty control; 8 Compression and specialization (8.3 Development and Limitations); 9 Future directions (9.7 Limitations of this survey); 10 Conclusion; Appendix A.
- (1) check: the subject is post-training of pretrained time series foundation models; the bases adapted in the text are Chronos, Moirai, TimesFM and Timer (Sections 4 to 8). Supported as a main subject, although LLM-based models are not a section of their own.
- (2) dash: no hit for "diffusion" in Sections 1 to 10 or Appendix A. The nearest content is the RefineBridge row of Appendix A, Table 5 ("Generative bridge refiner"), a refinement model, not a diffusion forecaster. (3) dash: no flow matching ("Flow-of-Ranks" in Section 8 is unrelated). (4) dash. (5) dash: type of generation is not an axis; the taxonomy follows the post-training method (Section 3).
- (6) circle: the "Scope and methodology" paragraph of Section 1 gives the cutoff (April 2026) and the inclusion criteria (a specific post-training technique with empirical evaluation); Section 9.7 states that coverage is representative and not exhaustive, and that category assignment involved subjective judgment. No search string, database, screening stages or counts, and no flow diagram. Correction to the earlier note: the inclusion criteria sit in Section 1, not in Section 2.
- (7) circle: Section 7 (7.2 coverage guarantees; 7.5 exchangeability of calibration and test windows), Section 4.4 ("gains reported under a single metric do not show that the pretrained model's probabilistic forecasts are preserved"), Section 3.2 (coverage can degrade under test-time adaptation), and Section 8.3 ("Evaluation practices also need strengthening"). Guidance and remarks on evaluation of post-training methods, no count over a defined set of studies, hence circle.
- Result: the Table 1 row (check, dash x4, circle, circle) is supported. No change.
