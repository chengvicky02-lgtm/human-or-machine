# Pilot dataset card

The pilot uses 1,036 original audio files. There are 519 human FMA tracks, 200 SONICS Suno tracks, 200 SONICS Udio tracks, and 117 FakeMusicCaps clips. Training has 621 tracks, validation has 208, and test has 207. The five FakeMusicCaps generators have only four or five clips each in the test partition. Their ROC-AUC values are exploratory and F1 depends on the positive prevalence against the common human panel.

| Source | Audio checked locally | Labels and groups | Terms |
| --- | --- | --- | --- |
| [SONICS](https://huggingface.co/datasets/awsaf49/sonics) | Generated MP3 audio from the authors' pinned ZIP shards | Author CSV `source` and `algorithm` joined on the published filename. Grouped by the upstream prompt ID. | Hub card lists CC BY-NC 4.0. |
| [FakeMusicCaps](https://doi.org/10.5281/zenodo.15063698) | Real generated WAV members | Generator directory and exact 11-character MusicCaps source ID. `MusicGen_medium` maps to MusicGen. AudioLDM2, MusicLDM, Mustango and Stable Audio Open use author directories. | Zenodo record lists CC BY-NC 4.0. |
| [FMA small](https://github.com/mdeff/fma) | Real MP3 members from the authors' 30-second clips archive | Upstream numeric track ID, artist ID and per-track license. | Per-track Creative Commons licenses from the upstream metadata are retained in the local inventory. |

The primary SONICS release exposed a real-song CSV with YouTube IDs and provided bundled audio for the synthetic half. The SONICS real-song audio and the corresponding human MusicCaps audio were unable to be verified from the respective primary archives for this run. The human comparator is FMA. The official FakeMusicCaps archive contains 27,605 generated clips from five models. The official FMA small archive is about 7.68 GB and the FakeMusicCaps ZIP is about 12.9 GB. Selective retrieval avoided downloading entire audio archives. The archive indexes joined 49,074 SONICS generated members and exposed 5,521 cleanly named members per FakeMusicCaps generator. Three Mustango selections remained unfilled after Zenodo returned HTTP 429. One FMA file failed the predeclared decoding check before splitting.

The local manifest preserves dataset source and generator, source-group ID, sample and track IDs, path, class, sample rate, duration, container format and estimated container bitrate, channel count, available genre and language, split and exact checksums. SHA-256 is applied to original bytes and decoded float32 PCM with sample rate and channels. A subset of MP3 members emitted decoder warnings even though the archive CRC and decoded sample checks passed. Container durations for some MP3s may reflect header estimates. The manifest records the decoder's duration for reproducibility. No acoustic near-duplicate or cover-song matching was applied.

The expanded selection acquired all 3,000 requested files. Three FMA members failed the same decoding check, leaving 1,497 human and 1,500 AI tracks, with 1,799 tracks in training, 599 in validation, and 599 in test. This profile yielded 5,694 clips because the 300 FakeMusicCaps files were too short for two non-overlapping windows. It reused the same sources and some of the pilot's archive members.

An exact-caption audit joined all 117 pilot and 300 expanded FakeMusicCaps samples to [Google's pinned MusicCaps caption index](https://huggingface.co/datasets/google/MusicCaps/tree/0a51889b340037bb75a9a0858af2e4ece21f7f89). It found zero exact normalized caption clusters crossing splits in either manifest and zero exact captions shared by distinct source IDs in either selection. Source caption text remains in the ignored upstream data directory.

## Use and identifiability

Training and evaluation support noncommercial course research. The source perfectly separates the labels in this pilot. Within-source evaluation with both classes and a matched human counterpart would be needed to estimate detector sensitivity independent of corpus. The MP3-only subset still compares FMA against SONICS. A common output sample rate or MP3 treatment can standardize the input representation while upstream codec, channels, genres, and recording conditions can remain distinguishable. Language is missing for many tracks and the corpus genre tags use different taxonomies.

Archive metadata IDs and exact checksums support identifying files without shipping the audio through Git. Test predictions and derived summaries can be inspected locally. No source audio is committed.
