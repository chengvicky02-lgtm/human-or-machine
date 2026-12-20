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

## Stress tests and augmentation

At 64 kbps MP3, the CNN retained its pilot ROC-AUC and F1 of 1.000. With 5 dB additive noise, the final-block-tuned AST reached ROC-AUC 0.867 and F1 0.679, ahead of the frozen AST at 0.763/0.110, CNN at 0.696/0.000, and MFCC at 0.594/0.000. This is evidence of a better result for tuned AST under this specified noise condition on the held-out cohort.

With a one-second crop, the CNN's ranking remained at ROC-AUC 1.000 while its fixed-threshold F1 fell to 0.000. At one second, frozen and tuned AST produced false positive rates of 0.856 and 0.904. The missing context and resulting right padding are part of this intervention. These results separate ranking performance from the behavior of a decision threshold selected on ten-second validation clips.

Augmentation improved CNN ROC-AUC at 10 dB from 0.714 to 0.774 in the all-generator experiment. F1 stayed at 0.000 at the fixed validation thresholds. Clean F1 moved from 1.000 to 0.995. With Suno training and Udio held out, augmented training increased the 10 dB ROC-AUC from 0.482 to 0.527 while clean F1 declined from 0.947 to 0.857. The tested augmentation did not solve threshold transfer or materially improve decision-level F1 under these conditions.

## Failure cases and scope

The clean frozen AST produced 3 false positives and 10 false negatives. The tuned AST produced 10 false positives and 12 false negatives. The local failure table lists the errors, per-track audio properties, and distances from each model's validation threshold. The duration experiments expose different failure directions for CNN and AST, and the noise experiment shows the best clean model can be the weaker choice after audio degradation.

About 55 seconds went into the pilot waveform/MFCC/mel cache, 15 seconds into official AST preprocessing, and 12 seconds into frozen AST embedding extraction. Fitting the CNN took 4.7 seconds for eight epochs. Final-block AST tuning took 44.1 seconds for four epochs on the RTX 5070 and updated 7,090,177 parameters. The pilot timing CSVs distinguish cached classifier inference from measured end-to-end local inference. Bootstrap intervals capture sampling variability inside this selected corpus. They do not describe performance in a new corpus.

Scores are uncalibrated. The results apply to these datasets and perturbations. Exact duplicate checking was performed. Acoustic near-duplicate, matched human MusicCaps, equivalent same-source human controls, and language-matched evaluations were unavailable or unverified. UMAP and score timelines are exploratory figures. See [the data card](dataset_card.md) and [agent log](agent_log.md) for provenance.
