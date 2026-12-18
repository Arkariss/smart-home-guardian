# Executive summary

Most homes already have ears and eyes. A smoke detector listens for smoke particles, a camera watches the kitchen, a microphone picks up the room, and a hub logs temperature and air quality. What they do not have is a way to compare notes. Each device raises its own alarm, on its own threshold, with its own blind spot. A camera can see smoke but cannot hear glass break. A smoke sensor can smell a fire but has no idea that a window just shattered. An audio monitor can recognise both, but it also hears the television, the vacuum cleaner and the door.

**Smart Home Guardian** is a local multimodal safety layer that combines those three independent senses — video, non-speech audio and IoT sensor readings — into one three-class decision: `normal`, `fire_smoke` or `glass_break`. It runs entirely on the local machine. There is no cloud call, no external AI API, no large language model and no speech-to-text. We trained six models, compared two approaches per modality, and let validation data — never test data — choose the winner. A small late-fusion classifier then learns how much to trust each sense for each class.

The measured result is encouraging and deliberately modest. On 900 held-out fusion scenarios, logistic late fusion reached **0.742 accuracy and 0.742 macro-F1**, compared with **0.673** for the best single modality (audio) and **0.376** for a naive average of the same three probability vectors. That is a **+7.0 point macro-F1 gain over the best single sense** and a **+36.6 point gain over averaging**. The gain is not cosmetic: averaging never detected glass break at all (recall 0.000), because two of the three senses always vote "normal" on glass. The learned combiner recovered **0.609 glass-break recall** while also improving fire/smoke recall to **0.765**. For fire-versus-rest ranking, fusion reached **AUC 0.932 and average precision 0.899**, against 0.823 / 0.782 for the best single modality.

We also measured where the system fails. At 10% simulated modality dropout and false triggers, false-alarm rate was **14.6%**. When that noise rose to 30%, macro-F1 fell from 0.858 at the clean operating point to **0.431**, and false alarms rose to **80.8%** of normal scenarios. The confusion matrix shows that 63 of 319 fire scenarios were predicted as normal — the most dangerous error — and 97 of 294 glass-break scenarios were missed. These are not footnotes. They define the next phase of work.

This report describes a working prototype, not a certified safety device. The fusion testbed uses real held-out rows from three independent datasets, but their alignment into "incidents" is simulated; the three datasets were never recorded together. Training ran in a documented `FAST_MODE` (800 D-Fire images, 8 epochs, 416 px). Some data licences — notably ESC-50's non-commercial terms — must be resolved before any commercial launch. The final section lays out a pilot plan for three installer partners and 50–100 homes to test the things a prototype cannot: real false-alarm tolerance, field drift and willingness to pay.

> **The bet in one sentence.** A home does not need a smarter single sensor; it needs a local referee that knows which sense to believe, says so with a probability, and never sends the living room to the cloud.

# 1. The problem: three senses, three blind spots

The home-safety market has a strange gap in the middle. Sensors are cheap and plentiful, cameras are already installed for security or baby monitoring, and smart speakers have microphones. Yet the alarm logic is still single-sense. A smoke alarm does not know that the camera also sees smoke. A camera analytics package does not know that the microphone just heard a siren. A sensor hub does not know that a window broke.

Each modality is useful precisely because it fails differently:

- **Video** sees flame and smoke, including a fire that has not yet reached a smoke sensor. But a camera cannot see gas, cannot hear glass, and can be fooled by steam, fog, dust or an orange sunset.
- **Audio** hears crackling fire, alarms, sirens and breaking glass in the dark, around corners, and outside the camera's field of view. It is also the only one of our three modalities with any signal for glass break. But it hears televisions, vacuum cleaners, dogs and door knocks, and it says nothing about smoke concentration.
- **IoT sensors** read the physical environment: temperature, humidity, TVOC, eCO2, raw H2 and ethanol, pressure, particulate matter and particle counts. A strong sensor model is excellent at its own binary task. It is also blind to glass break, sensitive to calibration and drift, and unable to tell a burnt toast from a real fire on its own.

We did not assume this hierarchy; we measured it on the same held-out scenarios used for fusion. In the three-class test, video alone scored **0.298 macro-F1** and audio alone **0.673**, while sensors alone scored **0.444**. Both video and sensors had **0.000 glass-break recall** — not because their models were weak, but because neither dataset contains a glass-break class. The gap is structural.

> A late alarm and a false alarm are both expensive. One costs safety; the other costs trust. A useful system has to navigate the trade-off deliberately, not hide it behind a single accuracy number.

# 2. The solution: one local guardian

Smart Home Guardian treats the three modalities as witnesses, not competitors. Each witness produces the same small contract: a three-element probability vector for `normal`, `fire_smoke` and `glass_break`. Late fusion takes the nine numbers and returns three calibrated-by-softmax class scores. The application uses a logistic-regression combiner; if a modality is missing, it falls back to the average of whichever vectors are available.

The product behaviour is intentionally simple enough to explain in one breath:

1. **NORMAL** — nothing actionable; the interface stays quiet.
2. **WARNING** — video sees fire or smoke, but no other sense has confirmed it yet. The system emits a warning beep. It does not wait to react, and it does not yet scream.
3. **CRITICAL** — audio or sensors confirm the fire, or audio detects glass break. The system escalates to a siren and records the event.

This state machine is the practical answer to the "early warning vs false alarm" trade-off. A video-only fire is worth a warning; it is not worth waking the street. A second sense moves the decision from "look" to "act".

Every run produces evidence, not just a score. The pipeline annotates each processed frame with bounding boxes, the current state and the fused fire probability, muxes a generated warning beep and siren into the soundtrack, and writes an **H.264/AAC MP4**. The Streamlit application shows the live alert banner, the annotated frame, per-modality scores, an event log and the saved video. A user can also run the same pipeline headlessly from a notebook or script.

![The Streamlit prototype during a real run on the demo clip. The banner is CRITICAL; the annotated frame shows the detected smoke region and the fused fire score of 0.99.](../presentation/assets/app_full.png)

Two choices matter more than any single model. First, the interface and the evaluation call the **same `src/` pipeline**; there is no silent train/serve divergence. Second, the whole path is local: no external AI API, no LLM, no speech-to-text, no cloud dependency. The microphone is a sensor, not a transcript.

# 3. Who it is for, and how it could make money

The first customer is not a smart-home enthusiast. It is the **connected family** — often an adult aged 30–55 who already owns a camera or a smart speaker and worries about an older relative living alone. That household does not want another gadget on the wall; it wants fewer blind spots and fewer nuisance alerts. This is the beachhead because the installation cost is near zero: the software uses cameras, microphones and sensors that are already there.

The expansion market is **landlords and small multi-family properties**, where retrofit safety monitoring is cheaper than rewiring or replacing hardware across every unit. The channel is **security installers and smart-home OEMs** who can embed the fusion layer into their own products under a licence. Software-only retrofit is the wedge; the same core runs on an edge device, so cloud costs are optional rather than built into the unit economics.

| Offer | Price | What it includes | Status |
|---|---|---|---|
| Guardian Core | Free | Single local stream, three-class alerts, community edition | Acquisition and feedback loop |
| Guardian Pro | $9 / home / month* | Multi-camera support, health checks, encrypted backup, family notifications | Consumer subscription hypothesis |
| Guardian Properties | $3 / unit / month* | Fleet dashboard, audit log, installer integrations | B2B subscription hypothesis |
| OEM / SDK licence | Annual per device* | Embedded late-fusion layer and evidence API | Licensing hypothesis |

\* All prices are **hypotheses to test in pilots**, not observed revenue or validated willingness to pay. No market-size estimates are claimed in this report.

The go-to-market plan is correspondingly concrete: recruit **three installer pilots**, instrument **50–100 homes**, measure false alarms per week, detection latency, drift and support cost, then decide whether to pursue a subscription or an OEM channel first. Two honest caveats belong on this page. Commercial launch requires replacing or licensing the non-commercial ESC-50 audio data and clarifying the sensor dataset's terms. And a safety product cannot be sold on a 900-scenario simulation alone; the pilot is where the business case is earned.

# 4. Data: three independent views, one rule

We used three public datasets, one per modality. They share no samples and were never recorded together. That is the core scientific limitation of the project and also the reason the fusion protocol had to be designed carefully.

| Modality | Source | Full dataset | Working set in this run | Test split | Licence notes |
|---|---|---|---|---|---|
| Video | D-Fire | 3,000 / 500 / 500 images (train / val / test) | 800 / 200 / 200 images | 200 images | Core annotations CC0; upstream sources vary |
| Audio | ESC-50 | 2,000 environmental clips, 50 categories | 560 clips from 14 categories | 112 clips | CC BY-NC 3.0 — non-commercial |
| Sensors | Smoke Detection IoT | 62,630 rows, 13 numeric channels | 62,630 rows, chronological blocks | 12,527 rows | Licence not stated — must be cleared |

### D-Fire (video)

D-Fire contains fire and smoke detection images with bounding boxes, including hard negatives such as fog, clouds and sunset. We used the fixed 3,000 / 500 / 500 manifest from the Kaggle repack described in the repository, then trained on the documented FAST subset of 800 / 200 / 200. Image paths were checked to be disjoint across splits. The full manifest has 1,643 fire/smoke and 1,357 normal training images; the test manifest has 276 fire/smoke and 224 normal images. In this run the detector was fine-tuned for 8 epochs at 416 px.

### ESC-50 (non-speech audio)

ESC-50 is an environmental sound benchmark, not a speech corpus. We selected folds 1–3 for training, fold 4 for validation and fold 5 for test, yielding 336 / 112 / 112 clips. Fourteen categories were mapped into our three classes: `fire_smoke` = crackling fire, siren, clock alarm; `glass_break` = glass breaking; `normal` = ten household categories. The resulting pool is 400 normal, 120 fire/alarm and 40 glass clips (test: 80 / 24 / 8). Each clip is loaded as a 2-second, 22,050 Hz mono window. There is no speech and no transcription.

### Smoke Detection IoT (sensors)

The sensor dataset has 62,630 rows with 13 channels: temperature, humidity, TVOC, eCO2, raw H2, raw ethanol, pressure, PM1.0, PM2.5 and four particle-count columns (NC0.5, NC1.0, NC2.5, CNT). The target is the binary `Fire Alarm` flag. Rows are sorted by UTC and split into contiguous 60% / 20% / 20% blocks — no random shuffling. The global chronological validation block turned out to be single-class, which would have made macro-F1 undefined. We documented a fallback: contiguous 60 / 20 / 20 blocks *within each class*, preserving time order. The resulting splits are 37,577 / 12,526 / 12,527 rows; the test block contains 8,952 fire and 3,575 normal rows.

> **Test is sacred.** No split was used for training, early stopping, model selection, meta-training or tuning noise levels. The test set was read once for the final report. Seed 42 fixes scenario generation.

The repository also supports an optional `data/external_test/` folder for fresh uploads; when it is empty, the pipeline does not break. We did not invent accuracy labels for unlabeled user files.

# 5. System architecture: one pipeline, three callers

The architecture is modular because the modalities are genuinely different. It is unified because a safety decision cannot have three separate definitions of "fire".

| Stage | Video lane | Audio lane | Sensor lane |
|---|---|---|---|
| Input | Frames from a clip or camera | 2-second non-speech windows | 13-channel time series |
| Model | Fine-tuned YOLOv8n | 40 MFCC + RBF SVM | Class-weighted Random Forest |
| Output contract | `[p_normal, p_fire, 0]` | `[p_normal, p_fire, p_glass]` | `[p_normal, p_fire, 0]` |
| Failure mode | Steam, fog, low light | TV, alarms, household knocks | Drift, calibration, no glass signal |

The modality engines feed a **late-fusion** block: nine probabilities in, three class scores out. A logistic-regression model trained only on the 600 validation scenarios combines them. If a modality is unavailable at inference time, the pipeline falls back to the arithmetic mean of the available vectors. On top of fusion sit decision thresholds, temporal smoothing (mean fire score over a short window), the NORMAL → WARNING → CRITICAL state machine, alert sound generation and an annotated H.264/AAC evidence file.

The same `src/` package powers the training/evaluation notebooks, the headless pipeline and the Streamlit interface. This matters for honesty: the numbers in this report were produced by the same prediction functions that the demo runs. The boundary at the bottom of the diagram is equally deliberate: **0 external AI APIs, 0 LLMs, 0 speech-to-text, 0 cloud calls**.

# 6. Models and methodology: six models, validation decides

We trained or fine-tuned six models — two per modality — and compared them under a fixed rule. Video candidates were ranked by validation mAP50; audio and sensor candidates by validation macro-F1. The test column was opened only after the winner was locked.

| Modality | Candidate A | Candidate B | Selection metric | Winner | Val | Test |
|---|---|---|---|---|---|---|
| Video | YOLOv8n (batch 16) | YOLOv8s (batch 8) | val mAP50 | **YOLOv8n** | 0.422 | 0.400 |
| Audio | 40 MFCC + RBF SVM | Log-mel 64 + 3-block CNN | val macro-F1 | **MFCC + SVM** | 0.704 | 0.760 |
| Sensors | Random Forest | Gradient Boosting | val macro-F1 | **Random Forest** | 1.000 | 0.899 |

![Validation and test scores for all six models. Validation chooses the winner; test is reported once.](../presentation/assets/chart_model_comparison.png)

**Video.** Both YOLO detectors were fine-tuned on the same FAST data for 8 epochs at 416 px on an RTX 3050 Laptop GPU. YOLOv8n trained in about 401 seconds and won on validation mAP50 (0.422 vs 0.386), with 0.197 mAP50-95 and 0.466 precision / 0.420 recall. On test it reached **0.400 mAP50** and **0.180 mAP50-95**; YOLOv8s reached 0.396 mAP50. More capacity did not help at this data scale: the smaller model generalised slightly better and trained faster. For fusion, the maximum smoke/fire detection confidence becomes the fire probability; video contributes zero probability to glass break.

**Audio.** The SVM sees 40 MFCC coefficients summarised by mean and standard deviation, standardised, with an RBF kernel (`C=10`, balanced class weights). The CNN is a small three-block convolutional network over 64-band log-mel spectrograms with batch norm, max pooling, global average pooling and dropout 0.25, trained for 8 epochs. On validation, the SVM's macro-F1 was **0.704** against **0.549** for the CNN. On test, the SVM reached **0.760 macro-F1** and **83.9% accuracy**; the CNN reached 0.645 macro-F1, with fire recall of only 0.292. The SVM's test precision/recall was normal 0.878 / 0.900, fire 0.739 / 0.708 and glass 0.714 / 0.625. On a small non-speech dataset, a simple kernel model beat the CNN; the CNN's slightly lower false-alarm rate (6.25% vs 10.0%) did not compensate for the lost fire recall.

**Sensors.** Random Forest used 50 trees in FAST_MODE, balanced class weights and median imputation; Gradient Boosting used 35 trees at learning rate 0.08. Random Forest scored a near-perfect 0.9998 validation macro-F1, but test macro-F1 dropped to **0.899** with 91.0% accuracy. Test recall for fire was **0.875** and for normal 0.9997; false-alarm rate was effectively zero (0.00028). Gradient Boosting collapsed on the chronological test block: **0.081 accuracy and 0.075 macro-F1**, with zero fire recall and 71.7% false alarms. That collapse is a distribution-shift warning, not a tuning opportunity. We did not rescue it by leaking the test block.

**A note on metrics.** Accuracy alone would flatter a model that predicts the majority class. We report **macro-F1** (the unweighted mean of per-class F1), per-class precision/recall, false-alarm rate (`P(predicted ≠ normal | true normal)`), confusion matrices, and fire-versus-rest ROC-AUC / average precision. Fusion is evaluated against three single-modality baselines, all pairwise ablations and both fusion methods on the same 900 scenarios.

# 7. Late fusion: teaching three partial answers to agree

Fusion is deliberately small. Each modality outputs three probabilities, so a three-modality scenario is nine numbers. Two methods were compared:

- **Simple average** — the unweighted mean of the three vectors. It requires no training and is transparent. It also assumes every sense is equally trustworthy for every class, which is false: video and sensors can never emit a glass-break probability.
- **Logistic regression** — a multinomial meta-classifier over the nine probabilities, trained **only on 600 validation scenarios** (`C=1.0`, `max_iter=2000`). It learns per-class weights: trust audio for glass, trust video and sensors more for fire.

Because D-Fire, ESC-50 and the IoT dataset were never recorded together, we built a controlled fusion testbed. For each scenario, a true class is drawn, then one real held-out row per modality is drawn from the corresponding class pool *within the same split*. Video and sensors use normal rows when the true class is glass, since neither has a glass class. With probability 10%, a modality is replaced by an uninformative normal row (`modality_dropout`); with probability 10%, it is replaced by a wrong-class row (`false_trigger_rate`), simulating a TV, steam or a stray alarm. Levels were fixed in the notebook before evaluation. Scenarios are 500 train / 600 validation / 900 test; the test set contains 287 normal, 319 fire/smoke and 294 glass-break cases. Robustness curves add clean (0%), 5%, 20% and 30% noise, refitting the combiner on validation scenarios at each level.

> **Honest boundary.** The rows are real and held out; the alignment is simulated. These are not synchronised recordings of real incidents. The fusion numbers test whether the combination logic works under a controlled noise model, not whether the system is field-ready.

# 8. Results: what fusion buys, and what it costs

The headline finding is simple: **late fusion beats every single sense, and the learned combiner beats a naive average.**

![Three-class test macro-F1 on 900 scenarios. The learned combiner gains 7 points over the best single modality and 36.6 points over averaging.](../presentation/assets/chart_fusion_lift.png)

Logistic fusion reached **0.742 accuracy, 0.742 macro-F1 and a 0.146 false-alarm rate**. The best single modality, audio, reached 0.673 macro-F1; video alone 0.298; sensors alone 0.444. Averaging all three dropped to **0.376 macro-F1** despite having a much lower false-alarm rate (0.010), because it almost never predicted fire (recall 0.420) and never predicted glass (0.000).

| Configuration (test, 900 scenarios) | Accuracy | Macro-F1 | False-alarm rate | Recall normal | Recall fire | Recall glass |
|---|---|---|---|---|---|---|
| Video only (average) | 0.398 | 0.298 | 0.031 | 0.969 | 0.251 | 0.000 |
| Audio only (average) | 0.670 | 0.673 | 0.122 | 0.878 | 0.599 | 0.544 |
| Sensors only (average) | 0.540 | 0.444 | 0.070 | 0.930 | 0.687 | 0.000 |
| Video + audio (logistic) | 0.721 | 0.723 | 0.174 | 0.826 | 0.730 | 0.609 |
| Video + sensors (logistic) | 0.559 | 0.453 | 0.143 | 0.857 | 0.806 | 0.000 |
| Audio + sensors (logistic) | 0.753 | 0.750 | 0.195 | 0.805 | 0.837 | 0.612 |
| Video + audio + sensors (average) | 0.464 | 0.376 | 0.010 | 0.990 | 0.420 | 0.000 |
| **Video + audio + sensors (logistic)** | **0.742** | **0.742** | **0.146** | **0.854** | **0.765** | **0.609** |

Two ablations deserve attention. First, **audio + sensors** reaches 0.750 macro-F1 — slightly higher than the full three-modality model — while full fusion has a lower false-alarm rate (0.146 vs 0.195) and better normal recall. Video adds useful evidence for fire (full fire recall 0.765 vs 0.837 for audio+sensors, actually lower fire recall but higher fire precision and lower FAR); on this simulation, "more modalities" does not automatically mean a higher headline F1. Second, **video + sensors** never detects glass (0.000), confirming that audio is the only glass witness. These are the kinds of trade-offs an integrator must see instead of a single leaderboard row.

Per-class results for the full logistic model show what the learned trust buys. Average fusion predicts normal for almost everything (normal recall 0.990) and gets glass completely wrong. Logistic fusion pays for higher recall on fire and glass with a lower normal recall (0.854) and a 14.6% false-alarm rate. Is that a good trade? For a safety product, probably yes at the WARNING stage; for a subscription product with nuisance alarms, it needs pilot calibration. The system reports both sides rather than hiding one.

| Class (full logistic fusion) | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.605 | 0.854 | 0.708 | 287 |
| Fire / smoke | 0.833 | 0.765 | 0.797 | 319 |
| Glass break | 0.886 | 0.609 | 0.722 | 294 |

![Fire-versus-rest ROC and precision–recall curves. Logistic fusion and average fusion rank fire strongly; the difference appears in the thresholded three-class decisions.](../presentation/assets/chart_roc_pr.png)

The ranking curves tell a subtle story. Logistic fusion achieved **AUC 0.932 / AP 0.899** for fire-versus-rest; average fusion was almost identical at **0.931 / 0.898**. Audio was the strongest single ranker at 0.823 / 0.782, ahead of sensors (0.762 / 0.697) and video (0.706 / 0.595). Strong ranking does not imply good three-class decisions: average fusion ranks fire well but dilutes glass at the decision threshold. That is why macro-F1, per-class recall and the confusion matrix stay in the foreground.

![Fusion confusion matrix on the 900 test scenarios. Rows are true classes; columns are predictions.](../presentation/assets/chart_confusion.png)

The confusion matrix contains 668 correct decisions and 232 errors. The largest buckets are glass → normal (97), fire → normal (63), normal → fire (31), then glass → fire (18), fire → glass (12) and normal → glass (11). The 63 fire-to-normal misses are the most serious safety failure; the 31 normal-to-fire errors are the main cost to trust. The 97 glass-to-normal misses show how thin the audio-only lifeline is when the audio model is uncertain.

## Robustness: the cost of noise

![Macro-F1 and false-alarm rate as modality dropout and false triggers increase together from 0% to 30%. The learned fusion degrades gracefully at first, then steeply; averaging is weak throughout.](../presentation/assets/chart_robustness.png)

| Noise level (dropout = false triggers) | Logistic macro-F1 | Logistic FAR | Average macro-F1 | Average FAR |
|---|---|---|---|---|
| 0% (clean) | 0.858 | 0.028 | 0.439 | 0.000 |
| 5% | 0.805 | 0.114 | 0.416 | 0.003 |
| **10% (operating point)** | **0.740** | **0.171** | **0.398** | **0.007** |
| 20% | 0.591 | 0.335 | 0.296 | 0.052 |
| 30% | 0.431 | 0.808 | 0.236 | 0.035 |

At the pre-registered 10% operating point, logistic fusion holds a 0.740 macro-F1 with a 17.1% false-alarm rate (the 900-scenario table reports 0.146 because robustness uses a separately seeded set). As noise increases, the learned combiner's advantage erodes: at 30% noise it falls to 0.431 macro-F1 and 80.8% FAR. The practical lesson is that fusion is a strong prior, not a substitute for clean sensors. A field deployment must monitor modality health and degrade to a safer, more conservative alert policy when signal quality drops.

# 9. Error analysis: where it fails

The error breakdown is more useful than the aggregate score because it points to concrete engineering work.

| Error type | Count | What it means |
|---|---|---|
| Glass break → normal | 97 | Audio missed or was outvoted; video and sensors have no glass signal |
| Fire / smoke → normal | 63 | Dangerous miss; audio or sensors failed to confirm video evidence |
| Normal → fire / smoke | 31 | Main false-alarm bucket; costs user trust |
| Glass break → fire | 18 | Audio confusion between fire/alarm and glass categories |
| Fire / smoke → glass | 12 | Audio confuses glass with fire-related sounds |
| Normal → glass | 11 | Rare false alarm from an audio-only event |

The simulator's corruption flags add another lens. Among the 232 errors, the largest associated corruption counts were audio false triggers (57), audio dropped (56), video false triggers (45), video dropped (29), sensor false triggers (29) and sensor dropped (20). Note that these are **error associations**, not shares that sum to 232 — one scenario can carry several corruptions. They confirm the pattern: audio is the most critical and most fragile witness because it carries the exclusive glass signal; video false triggers and fire-to-normal misses are the next priorities.

The audio model's errors also show category-level confusion: crackling fire and sirens were sometimes predicted as normal, and household sounds such as a clock tick or door knock occasionally triggered fire/glass. A larger, better-balanced audio set and explicit "unknown/uncertain" handling are natural next steps. On the video side, small smoke plumes and sunsets are known D-Fire failure modes; the FAST_MODE detector's 0.400 test mAP50 is the main limiting factor, not the fusion layer.

# 10. Limitations and risks

We would rather state these plainly than discover them in a pilot.

1. **Simulated alignment.** Real rows, simulated incidents. The scenarios do not model causal timing (glass breaks, then a fire starts) or correlated failures; a shared power outage could take all three senses down together.
2. **FAST_MODE model quality.** The prototype trained YOLO on 800 images for 8 epochs at 416 px. Test mAP50 is 0.400. The full path (3,000 images, 20 epochs, 640 px) is coded but not yet reported; video-only errors would shrink with full training.
3. **Voice and microphone reality.** ESC-50 is clean, short, non-speech audio. A real kitchen has reverberation, overlapping speech, music and device-specific microphones. ESC-50 is also CC BY-NC 3.0, unsuitable for commercial launch without a licence or replacement dataset.
4. **Sensor drift and data terms.** The sensor model's validation-to-test drop (0.9998 to 0.899) and Gradient Boosting's collapse show how sensitive tabular models are to time shift. The dataset's licence is not clearly stated.
5. **Glass break is audio-only and imperfect.** Recall is 0.609; 97 glass scenarios were missed. One microphone is a single point of failure; multi-microphone fusion or a dedicated glass-break signal is future work.
6. **False alarms.** A 14.6% false-alarm rate at 10% noise is too high for a finished consumer product. Nuisance alarms are the fastest way to lose a household's trust.
7. **Privacy and storage.** Local inference reduces data movement, but the system still records annotated video. Consent, access control, encryption, retention limits and a clear "delete evidence" flow are mandatory before deployment. Optional encrypted backup appears only as a product hypothesis; it is not implemented in the prototype.
8. **Not a certified safety device.** The prototype does not replace smoke/fire alarms, emergency services or building codes. It is a research and product prototype that must be validated and certified appropriately before any life-safety claim.
9. **Business numbers are hypotheses.** Prices and segment choices are not validated by market research or revenue data. The pilot is designed to test them.

# 11. From prototype to pilot: what comes next

The next phase is deliberately narrow. First, run the full D-Fire configuration and report video metrics alongside the FAST_MODE baseline; add probability calibration and operating-point tuning on validation data. Second, replace or license the audio corpus, add multi-microphone robustness and a conservative "unknown audio" state. Third, put the system in front of **three installer pilots and 50–100 homes** for eight to twelve weeks.

Success in those pilots is not a bigger macro-F1 on a synthetic table. It is a measurable operating curve: **missed fire events, false alarms per home per week, time-to-warning, audio/video dropout rate, sensor drift, and the number of alerts a household actually acts on**. If the system cannot beat a conventional single-sense setup on nuisance alarms while preserving early warning, the product should change — not the metric. If it can, the evidence will be far stronger than any benchmark simulation.

The ask is simple: three pilot partners willing to instrument real homes, and the time to turn a credible prototype into a trustworthy guardian.

# 12. Reproducing the work

Everything needed to inspect or rerun the project is in the public repository: `https://github.com/Arkariss/smart-home-guardian`.

| Component | Where to find it |
|---|---|
| Data preparation and training | Notebooks `00`–`04` (executed; outputs saved) |
| Shared inference and fusion code | `src/` (`pipeline.py`, `fusion.py`, `video.py`, `audio.py`, `sensors.py`) |
| Interactive application | `app.py` (Streamlit) |
| Measured tables and figures | `results/` (CSV, JSON, PNG, `demo_output.mp4`) |
| English report and pitch deck | `report/` and `presentation/` |
| Setup and commands | `README.md`, `requirements.txt` |

**Environment.** Python 3.12.2 on Windows 11; PyTorch 2.5.1+cu124; CUDA available on an NVIDIA GeForce RTX 3050 Laptop GPU (4.29 GB). Random seed 42. `FAST_MODE=True`: 800 / 200 / 200 D-Fire images, 8 YOLO epochs at 416 px, 8 audio CNN epochs. Fusion noise: dropout 0.10, false triggers 0.10; scenarios 500 / 600 / 900.

**Commands.**

```bash
pip install -r requirements.txt
streamlit run app.py          # interactive demo
jupyter notebook notebooks/   # 00 -> 04 in order
```

Set `SMART_FAST_MODE=0` for the full configuration; note that full training needs more GPU time and will overwrite the FAST_MODE artifacts, so keep a copy if you want to compare.

**Verified demo.** The smoke test processed **12 frames** of the 12-second held-out clip, recorded **2 alerts**, found audio and sensors available, and muxed warning and siren sounds into H.264/AAC with `mux_error = None`. State transitions were NORMAL → WARNING at **5.0 s** (beep, fused fire 0.518) and WARNING → CRITICAL at **8.0 s** (siren, fused fire 0.9324). The Streamlit app processed the same clip with its default stride of 3 (20 frames, 2 alerts) and produced the screenshot shown earlier. Demo frames were chosen illustratively from held-out test data by video score; they were never used for metrics or tuning.

![A real frame from the recorded demo MP4 at 8.0 s: CRITICAL, fire_smoke, fused fire 0.93, with the detected region outlined.](../presentation/assets/demo_frame_fire.png)

# Appendix: final exam checklist coverage

| Requirement | Evidence in this project |
|---|---|
| Real user and business problem | Problem analysis (Section 1), audience and business model (Section 3) |
| At least three independent input types | Video (D-Fire), non-speech audio (ESC-50), 13-channel IoT sensors |
| At least two different AI methods | YOLOv8n/s; MFCC+SVM vs log-mel CNN; RF vs GB; logistic vs average fusion |
| Integration of AI modules into one task | Shared three-class late fusion and one NORMAL/WARNING/CRITICAL pipeline |
| Own training or fine-tuning of at least one model | All six models trained or fine-tuned; notebooks 01–04 |
| Compare at least two models/configurations by metrics | Validation/test tables for all modalities; fusion ablations; robustness curve |
| Multimodal vs single-modality comparison | Same 900 test scenarios: single modalities, pairwise and full fusion (Section 8) |
| Working application interface | Streamlit app with live alert banner, annotated video, event log, evidence MP4 |
| Testing on new data | Untouched test splits, optional `data/external_test/`, 0–30% noise stress test |
| Error, limitation and risk analysis | Error buckets, corruption analysis, nine explicit limitations (Sections 9–10) |
| Target audience and business model | Three segments, four offers, pilot-led go-to-market, pricing marked as hypotheses |
| Source code, README, report, presentation | Public GitHub repository; `report/`; `presentation/Smart_Home_Guardian_Pitch_EN.pptx/.pdf` |
| Hard constraint: no ChatGPT API / external AI API / LLM / speech-to-text | Fully local pipeline; 0 external AI APIs; no LLM; no Whisper or transcription |

*Data credits: D-Fire (smoke/fire detection benchmark), ESC-50 (Piczak, CC BY-NC 3.0), and the Kaggle Smoke Detection IoT dataset. The Streamlit screenshot and demo frames are outputs of the project's own pipeline. All charts were generated from the saved measurements in `results/`.*
