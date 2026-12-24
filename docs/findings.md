# Research findings

## Pilot in-distribution performance

The evaluation contains 207 original tracks, 104 human and 103 AI. The thresholds were selected on the separate validation partition. ROC-AUC intervals are 95% grouped bootstrap percentiles. Source separation between FMA humans and SONICS/FakeMusicCaps positives limits the conclusions.

| Detector | ROC-AUC | ROC-AUC 95% CI | F1 | Accuracy | False positives / false negatives |
| --- | ---: | --- | ---: | ---: | --- |
| MFCC + logistic regression | 1.000 | 1.000–1.000 | 0.995 | 0.995 | 1 / 0 |
| Metadata control | 1.000 | 1.000–1.000 | 1.000 | 1.000 | 0 / 0 |
| Log-mel CNN | 1.000 | 1.000–1.000 | 1.000 | 1.000 | 0 / 0 |
| Frozen AST + logistic regression | 0.982 | 0.964–0.993 | 0.935 | 0.937 | 3 / 10 |
| Final-block-tuned AST | 0.965 | 0.941–0.984 | 0.892 | 0.894 | 10 / 12 |

The metadata control uses format, original rate, channel count, duration and container bitrate. It excludes the source name yet reaches a perfect ranking, even on the MP3-only evaluation subset. Every clean pilot test clip contains a complete ten-second window. Both the original MP3 subset and matched window lengths leave upstream recording and compression differences. Median clip RMS was −13.75 dBFS for FMA, −16.92 dBFS for SONICS, and −18.75 dBFS for FakeMusicCaps. The experiment provides no evidence that the CNN's near-ceiling performance comes from a generator-independent production cue. In-distribution results provide no advantage for the pretrained models in this corpus.

Median FMA files are stereo at 44.1 kHz with an estimated 270 kbps container bitrate. Both SONICS families are mono at 16 kHz with a median bitrate near 37 kbps. The FakeMusicCaps source files are mono 16 kHz WAV. Matching the output sampling rate and compression leaves these upstream differences in the signal.

## Unseen generators

The human test panel is held fixed at 104 FMA tracks, and both commercial-generator panels have 40 synthetic tracks. All training and validation instances of the target generator are excluded in each direction.

| Detector | Suno → Udio ROC-AUC | Suno → Udio F1 | Udio → Suno ROC-AUC | Udio → Suno F1 |
| --- | ---: | ---: | ---: | ---: |
| MFCC + logistic regression | 1.000 | 0.974 | 1.000 | 1.000 |
| Log-mel CNN | 1.000 | 0.947 | 1.000 | 1.000 |
| Frozen AST + logistic regression | 0.943 | 0.688 | 0.997 | 0.909 |
| Final-block-tuned AST | 0.905 | 0.540 | 0.938 | 0.545 |

The MFCC and CNN scores remain near ceiling across the two commercial generators. Their common SONICS-versus-FMA contrast remains present. The tuned AST's ROC-AUC decreased by 0.094 from the seen Suno panel to held-out Udio and by 0.054 from seen Udio to held-out Suno. The per-generator CSV includes the other five leave-one-generator-out experiments, alongside matched single-versus-multiple-generator budgets. Each FakeMusicCaps test panel has four or five positives, and the cross-corpus shift from SONICS to FakeMusicCaps includes changes in audio format, duration and generation method.

On the five FakeMusicCaps holdouts, frozen AST averaged 0.857 ROC-AUC, with individual values from 0.805 to 0.946. The tuned AST averaged 0.758, with a worst value of 0.594 on Mustango. In the distinct matched-budget experiment, each training condition used 120 AI tracks and 120 human tracks. The frozen AST's mean ROC-AUC against the five FakeMusicCaps targets was 0.623 for Suno alone, 0.746 for Udio alone, and 0.794 for 60 Suno plus 60 Udio tracks. The tuned AST's corresponding results were 0.494, 0.471, and 0.461. The observed benefit from increasing generator diversity varied with the representation and training strategy.

The expanded run repeated the cross-generator matrix for MFCC and frozen AST with 299 fixed human test tracks and 120 tracks per commercial-generator panel. Frozen AST ROC-AUC on Suno → Udio was 0.987, with F1 0.367. Udio → Suno reached 1.000 ROC-AUC at three-decimal precision and F1 0.979. Under a budget of 360 AI tracks and 360 human tracks, mean frozen AST ROC-AUC on the five FakeMusicCaps targets was 0.712 for Suno alone, 0.680 for Udio alone, and 0.699 for an even Suno/Udio mix. The expanded mixed run ranked between the two single-generator conditions by ROC-AUC and had the highest mean fixed-threshold F1 in that comparison (0.203).

## Stress tests and augmentation

At 64 kbps MP3, the CNN retained its pilot ROC-AUC and F1 of 1.000. With 5 dB additive noise, the final-block-tuned AST reached ROC-AUC 0.867 and F1 0.679, ahead of the frozen AST at 0.763/0.110, CNN at 0.696/0.000, and MFCC at 0.594/0.000. This is evidence of a better result for tuned AST under this specified noise condition on the held-out cohort.

With a one-second crop, the CNN's ranking remained at ROC-AUC 1.000 while its fixed-threshold F1 fell to 0.000. At one second, frozen and tuned AST produced false positive rates of 0.856 and 0.904. The missing context and resulting right padding are part of this intervention. These results separate ranking performance from the behavior of a decision threshold selected on ten-second validation clips.

Augmentation improved CNN ROC-AUC at 10 dB from 0.714 to 0.774 in the all-generator experiment. F1 stayed at 0.000 at the fixed validation thresholds. Clean F1 moved from 1.000 to 0.995. With Suno training and Udio held out, augmented training increased the 10 dB ROC-AUC from 0.482 to 0.527 while clean F1 declined from 0.947 to 0.857. The tested augmentation did not solve threshold transfer or materially improve decision-level F1 under these conditions.

## Failure cases and scope

The clean frozen AST produced 3 false positives and 10 false negatives. The tuned AST produced 10 false positives and 12 false negatives. The local failure table lists the errors, per-track audio properties, and distances from each model's validation threshold. The duration experiments expose different failure directions for CNN and AST, and the noise experiment shows the best clean model can be the weaker choice after audio degradation.

The pilot frozen AST assigned a score of 0.017 to MusicGen example `caps:musicgenmedium:BSLriWJ7hn8` against its threshold of 0.554. The tuned AST assigned a score of 0.762 to human example `fma:110629` against its threshold of 0.326. The false negative and false positive both have large margins from the respective threshold. The acoustic causes remain unverified.

About 55 seconds went into the pilot waveform/MFCC/mel cache, 15 seconds into official AST preprocessing, and 12 seconds into frozen AST embedding extraction. Fitting the CNN took 4.7 seconds for eight epochs. Final-block AST tuning took 44.1 seconds for four epochs on the RTX 5070 and updated 7,090,177 parameters. The pilot timing CSVs distinguish cached classifier inference from measured end-to-end local inference. Bootstrap intervals capture sampling variability inside this selected corpus. They do not describe performance in a new corpus.

Scores are uncalibrated. The results apply to these datasets and perturbations. Exact duplicate checking was performed. Acoustic near-duplicate, matched human MusicCaps, equivalent same-source human controls, and language-matched evaluations were unavailable or unverified. UMAP and score timelines are exploratory figures. See [the data card](dataset_card.md) and [agent log](agent_log.md) for provenance.

## Expanded in-distribution performance

The 2,997-track run produced 5,694 ten-second clips and a 599-track test set. It averaged up to two non-overlapping windows per track, and clips from each original track had equal total weight within their class during training. The pilot and expanded selections draw from overlapping source pools. Treat them as comparisons at different scale and window coverage.

| Detector | ROC-AUC | ROC-AUC 95% CI | F1 | Accuracy | False positives / false negatives |
| --- | ---: | --- | ---: | ---: | --- |
| MFCC + logistic regression | 1.000 | 1.000–1.000 | 0.998 | 0.998 | 0 / 1 |
| Metadata control | 1.000 | 1.000–1.000 | 1.000 | 1.000 | 0 / 0 |
| Log-mel CNN | 1.000 | 1.000–1.000 | 1.000 | 1.000 | 0 / 0 |
| Frozen AST + logistic regression | 0.984 | 0.976–0.992 | 0.949 | 0.950 | 9 / 21 |
| Final-block-tuned AST | 0.986 | 0.977–0.993 | 0.946 | 0.947 | 15 / 17 |

Expanded AST tuning took 514.5 seconds over eight epochs, with the epoch-seven checkpoint selected on validation. Its ROC-AUC was close to the frozen AST and its fixed-threshold F1 was slightly lower. The metadata control still classified every test track correctly. The added volume gives more test coverage within the same source design. The full four-model perturbation and matched augmentation evaluations use the 1,036-track pilot. The expanded cross-generator CSV covers MFCC and frozen AST.

## What matching changes

The matched study reused the Pilot splits. For the same 104 human tracks under matched test conditions, retraining reduced false positives from 103 to 69 for MFCC, 103 to 43 for CNN, 42 to 7 for Frozen AST and 40 to 11 for tuned AST. Frozen AST also missed 14 generated tracks after retraining, up from three. That trade-off matters when a false accusation is costly.

[Source treatment](../results/codec_sensitivity_pilot/protocol.json) · [Retraining record](../results/codec_matched_training_pilot/run.json) · [All four comparisons](../results/codec_matched_training_pilot/four_way_comparison.csv)

![Raw error counts across all sixteen model and condition pairs](../results/codec_matched_training_pilot/figures/four_way_confusion_matrices.png)

## Reading the operating points

The Expanded transfer curves show how a decision threshold can place two strong rankings at very different recalls. The threshold is selected on the seen generator. The human panel stays fixed across directions.

![Expanded Frozen AST ROC curves and validation operating points](figures/expanded_frozen_ast_roc.png)

[Expanded cross-generator table](../results/standard/metrics/cross_generator.csv) · [Pilot cross-generator table](../results/pilot/metrics/cross_generator.csv)

## Robustness and data composition

![Pilot performance under additive noise](figures/pilot-robustness-noise.png)

[Duration](figures/pilot-robustness-duration.png) · [MP3 bitrate](figures/pilot-robustness-mp3.png) · [Pitch](figures/pilot-robustness-pitch.png) · [Time stretch](figures/pilot-robustness-stretch.png) · [Augmentation](../results/pilot/metrics/augmentation.csv)

[Expanded composition](figures/expanded-dataset-distribution.png) · [Expanded performance](figures/expanded-model-performance.png) · [Pilot composition](figures/pilot-dataset-distribution.png) · [Pilot performance](figures/pilot-model-performance.png) · [Paired sensitivity](figures/pilot-codec-sensitivity.png)
