# Detector model card

The in-distribution suite trains MFCC and spectral statistics with logistic regression, a log-mel CNN, a frozen AST embedding linear probe, and a final-block-tuned AST detector. A metadata logistic regression is included as a dataset bias control. It does not predict on arbitrary demo uploads.

The CNN learns from standardized-shape log-mel features. AST loads the published AudioSet snapshot and the corresponding 16 kHz feature extractor. The tuned checkpoint stores the final encoder block, encoder layer normalization, and a binary head. Inference reloads the pinned base weights and overlays those trained tensors. Thresholds and training configurations accompany each checkpoint.

Use locally for research comparisons between a human cohort and known generative sources. The score is uncalibrated and the threshold was selected on pilot validation data. Newer model versions, unfamiliar generators, hybrids, stems, edits, other languages and corpora may behave differently. The training corpus predicts the label, so a strong score can reflect source or codec cues. Outputs should not be used as sole evidence in moderation, accusation, payment, or authorship decisions.

See [the findings](findings.md) and [the dataset card](dataset_card.md) for the measured scope and failure modes.
