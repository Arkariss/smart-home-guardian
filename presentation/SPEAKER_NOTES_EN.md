# Smart Home Guardian — Pitch speaker notes (English)

15 slides · 16:9 · 5-minute pitch + 3-minute live demo + Q&A. Notes are embedded in the PPTX as well.

## Slide 01 — Cover — 0:15 (bridge into pitch)

Open with the product, not the methodology: “A smoke alarm hears smoke. A camera sees flame. A microphone hears glass. In most homes these senses never talk to each other. Smart Home Guardian is the local AI layer that fuses all three into one early warning — and it never sends your home to the cloud.”

Then set the frame for the room: this is a 5-minute pitch followed by a 3-minute live demo and Q&A. The deck follows the exam timing exactly: Problem, Solution, Target Audience & Business Model, Dataset & System Architecture, AI Models & Methodology, Experimental Results & Metrics, Live Demo, Individual Questions. Point at the real screenshot on the right: it was captured from our running Streamlit app on a verified demo run. The code and evidence live at the GitHub link at the bottom.

## Slide 02 — Problem — 0:30

“Today's home safety is single-sense. A smoke detector does not hear glass break; a camera cannot smell smoke; a microphone gets confused by a TV. Look at our own held-out results: video-only gets a macro-F1 of 0.30 and never detects glass; audio is strongest at 0.67 but still misses fire and carries a 12% false-alarm rate; a strong sensor model reaches 0.90 on its own data, but it is binary — it cannot detect glass at all and drifts across time.”

“So the problem is not that sensors are missing. The problem is that each one only sees a piece of the incident — and a late alarm costs as much as a false one.”

Key message to land: no single modality is enough for a three-class safety decision.

## Slide 03 — Solution — 0:30

“Smart Home Guardian is a local fusion layer. We do not ask people to buy new hardware. We take three signals they already have: video frames, microphone audio, and smoke-sensor readings.”

Point across the flow: “Three very different models each produce the same thing — a three-class probability vector over normal, fire-smoke, and glass-break. Our late-fusion layer combines those nine numbers into one decision.”

“The product behaviour is deliberately simple: a normal state stays quiet; unconfirmed video fire raises WARNING with a beep; if audio or sensors confirm, it escalates to CRITICAL with a siren. Each sense can also run standalone in the app: audio-only fire or glass break raises CRITICAL with the siren, and a standalone sensor CSV raises CRITICAL too. The original soundtrack of the source video or audio plays alongside the analysis and is preserved in the saved output, mixed with the alert tones. Everything runs on the local machine: no cloud, no LLM, no speech-to-text.”

## Slide 04 — Target Audience & Business Model — 1:00

“Our beachhead is the connected family — especially the sandwich generation: people aged 30 to 55 who worry about parents living alone and already own a camera, a phone, and maybe a smoke sensor. They do not want another gadget; they want fewer blind spots and fewer false alarms.”

“The expansion market is landlords and small multi-family properties, where retrofit safety monitoring is cheaper than rewiring. The channel is security installers and smart-home OEMs who can white-label our fusion layer.”

“The business model is software-first. Guardian Core is free — one local stream, alerts, community edition — to drive adoption and data feedback. Guardian Pro is a consumer subscription hypothesis at around nine dollars per home per month for multi-camera support, health checks, optional encrypted backup, and family notifications. Guardian Properties is a per-unit B2B subscription hypothesis for fleet dashboards and audit logs. OEM/SDK licensing gives integrators our multimodal fusion engine.”

“Go-to-market is installer-led: three pilot partners, 50 to 100 homes, then an OEM channel. One honest caveat: every price on this slide is a hypothesis to validate in those pilots, not measured revenue. Commercial launch also requires replacing or licensing the non-commercial ESC-50 data. Our cost advantage is that we are software-only and run inference on the edge — cloud is optional, not required.”

## Slide 05 — Dataset & System Architecture — Part 1 (0:30 of 1:00)

“Three independent datasets, one per modality, and none of them is speech.”

“Video: D-Fire. The full manifest is 3,000 train, 500 validation, 500 test images with smoke, fire, and hard negatives. Because this is FAST_MODE, we trained on 800, 200, 200; image paths are checked disjoint across splits. Audio: ESC-50, 560 non-speech clips from folds 1–3, 4 and 5 — 336, 112, 112 — mapped from 14 acoustic categories into normal, fire/alarm, and glass-break. No speech, no transcription. Sensors: the IoT smoke dataset, 62,630 rows, 13 channels — temperature, humidity, TVOC, eCO2, PM, pressure and more. Because the global chronological validation block was single-class, we use a documented fallback: chronological 60/20/20 blocks within each class, no shuffling.”

“The rule that matters: test is sacred. It was never used for training, early stopping, model choice, or tuning the noise levels. Seed 42. `data/external_test/` is supported for new uploads; if it is empty, nothing breaks.”

## Slide 06 — Dataset & System Architecture — Part 2 (0:30 of 1:00)

“Here is the architecture in one picture. Each row is a lane. Video frames go through our fine-tuned YOLOv8n detector; two-second audio windows go through MFCC features and an RBF SVM; 13 sensor channels go through a class-weighted Random Forest. Each engine produces the same contract: a three-class probability vector over normal, fire-smoke, and glass-break.”

“All three vectors meet in late fusion — a logistic regression trained only on validation scenarios. If one modality is missing, the app falls back to the average of whatever is available.”

“On top sits the decision layer: thresholds, temporal smoothing, the warning/critical state machine, alert sounds, and the annotated H.264/AAC evidence file. The same state machine runs each sense standalone in the app — Multimodal, Video, Audio, or Sensors — and the original source audio plays alongside analysis and stays in the saved output. The Streamlit UI is just another caller of the same pipeline — notebooks, evaluation, and app all use `src/`, so there is no train-serve drift.”

“And the boundary: zero external AI APIs, zero speech-to-text, zero cloud calls — everything is local and reproducible.”

## Slide 07 — AI Models & Methodology — Part 1 (0:30 of 1:00)

“We did not just call a pre-trained API. Six models were trained or fine-tuned, two per modality, under one fixed selection rule: validation decides, test is read once.”

“Video: we fine-tuned YOLOv8n and YOLOv8s on D-Fire with identical data, epochs and image size — 8 epochs at 416 pixels. YOLOv8n wins on validation mAP50, 0.422 versus 0.386, and reaches 0.400 on test; YOLOv8s lands at 0.396. More capacity did not help at this FAST data scale.”

“Audio: MFCC statistics with an RBF SVM against a small three-block CNN on log-mel spectrograms. The SVM wins clearly on validation macro-F1, 0.704 versus 0.549, and on test, 0.760 versus 0.645. On a small non-speech dataset, a simple kernel model beat the CNN.”

“Sensors: Random Forest vs Gradient Boosting. Random Forest holds up at 0.899 test macro-F1; Gradient Boosting collapses to 0.075 because the chronological test block shifts the feature distribution. That is a useful warning about drift.”

“All of this is in FAST_MODE: 800 training images, 8 epochs, 416 pixels. The full-scale path is already coded: 3,000 images, 20 epochs, 640 pixels.”

## Slide 08 — AI Models & Methodology — Part 2 (0:30 of 1:00)

“Every modality outputs probabilities for normal, fire-smoke, and glass-break. So fusion is a small, inspectable problem: nine numbers in, three numbers out.”

“We compare two methods. Simple averaging needs no training and is transparent — but it treats all senses as equally trustworthy. It also fails badly on glass break, because video and sensors always output zero probability for glass; averaging dilutes the only signal that can hear it. Our second method is a logistic regression over the nine probabilities, trained only on 600 validation scenarios. It learns per-class trust.”

“How do we test fusion when the three datasets were never recorded together? We build controlled scenarios from real held-out rows of the same split: one video frame, one audio clip, one sensor row, aligned to a chosen true class. We inject 10% modality dropout and 10% false triggers — both fixed in advance, never tuned on test. Train is 500 scenarios, validation 600, test 900, with test supports of 287 normal, 319 fire, and 294 glass.”

“The honest boundary is on the slide: the rows are real, but the alignment is simulated. We report single-modality baselines, pairwise ablations, and the full three-modality fusion on that same test set, with accuracy, macro-F1, per-class precision/recall, confusion matrices, false-alarm rate, fire-vs-rest ROC/PR, and a robustness curve up to 30% noise.”

## Slide 09 — Experimental Results & Metrics — Part 1 (0:30 of 1:00)

“Here is the headline result. On 900 test scenarios, logistic fusion reaches 74.2% accuracy and a 0.742 macro-F1. The best single modality — audio — is 0.673. That is a 7-point gain from fusion itself, not from a stronger base model.”

“Just as important is what we compare against. Simple averaging of the same three probability vectors collapses to 0.376 macro-F1 and never detects glass break. The average is dragged toward normal by two senses that cannot hear glass at all. The learned combiner fixes that: glass recall rises to 0.609, and fire precision reaches 0.833 with recall 0.765.”

“Look at the per-class recall on the right: normal 0.854, fire 0.765, glass 0.609. It is not perfect — false-alarm rate is 14.6% under the 10% simulated noise — but it is the only configuration that keeps all three classes alive. And the fire-vs-rest ranking is strong: AUC 0.932, AP 0.899, versus 0.823 / 0.782 for the best single sense. The full table and confusion matrix are in the appendix.”

## Slide 10 — Experimental Results & Metrics — Part 2 (0:30 of 1:00)

“We stress-tested fusion instead of only reporting the clean number. Starting from the 10% operating point, we increased both modality dropout and false triggers together. At 10% noise the logistic fusion holds a 0.740 macro-F1 with a 17.1% false-alarm rate. At 20% it drops to 0.591, and at 30% it falls to 0.431. Simple averaging is already at 0.398 at the nominal setting and ends at 0.236. So the learned fusion is useful, but it is not magic — its advantage erodes as noise grows, and false alarms rise faster than missed detections.”

“Error analysis on the 900 scenarios tells us where the errors come from. 232 errors out of 900. The biggest bucket is glass break predicted as normal — 97 cases. Then fire predicted as normal — 63 cases — which is the dangerous direction. Normal predicted as fire is 31. Corruptions confirm this: audio false triggers caused 57 errors and dropped audio caused 56; video false triggers caused 45.”

“Limitations we are upfront about: the fusion scenarios are real rows but simulated alignment, not synchronized incidents; results are FAST_MODE — 800 images, 8 epochs, 416 pixels; ESC-50 is non-commercial; sensor performance depends on calibration and drift; and video-only mAP50 is 0.40. Those are the first things the next phase fixes.”

## Slide 11 — Live Demo — 3:00

Timing: about 30 seconds setup, 60 seconds run, 30 seconds evidence, 20 seconds optional single-sense check, 40 seconds narration and bridge — 3 minutes total.

“I will run the exact command from the README: streamlit run app.py. The sidebar has four analysis modes: Multimodal, Video, Audio, and Sensors. I keep the default Multimodal, choose demo/demo_fire.mp4, and set stride 5 and smoothing 3 to match the saved evidence. The original video plays with its own sound while the pipeline analyzes it. The clip is 12 seconds, 960 by 540, built from held-out test frames selected only by video score — never for metrics or tuning.”

Run it. “At the start the state is NORMAL. Around five seconds the detector sees fire and smoke; unconfirmed video evidence raises WARNING and plays the warning beep — fused fire probability 0.518. Nothing is confirmed by audio or sensors yet, so it does not scream. Around eight seconds the audio and sensor evidence arrives; the fused fire probability jumps to 0.932 and the state escalates to CRITICAL with the siren. The event log records both transitions, and the siren repeats every two seconds while CRITICAL persists.”

Open the saved evidence: “Every Multimodal or Video run writes an annotated H.264/AAC MP4 with the original audio kept and the alert tones mixed in — that is results/demo_output.mp4. You can see the bounding boxes, the alert banner, and the timeline. The smoke test recorded 12 frames, 2 alerts, audio and sensors available, mux_error = None.”

Optional single-sense check: “The same app can isolate one sense. Audio mode on an ESC-50 siren clip detected CRITICAL at 2.0 s, played the original clip alongside the analysis, and saved a WAV with the clip plus siren. Sensors mode on the demo CSV detects CRITICAL at 10.0 s from the 13 sensor channels. Video mode alone stays at WARNING because no second sense confirms the fire.”

Fallback: if the live app is slow or the room network blocks localhost, play results/demo_output.mp4 and show results/app_screenshot.png. Do not restart the app mid-demo; point to the saved MP4 and continue.

Then bridge: “That is the product loop: three senses, four ways to run them, one state machine, one evidence file — all local.”

## Slide 12 — Close & The Ask — 0:20

“To close: Smart Home Guardian is six trained models, three independent senses, one local decision, and a measured seven-point lift over the best single sense — with no cloud, no LLM, and no speech-to-text.”

“We are not claiming a finished commercial product. We are asking for three installer pilot partners and 50 to 100 homes to validate the two things a prototype cannot: real false-alarm tolerance and field drift. The full code, notebooks, results, and this deck are public at the GitHub link. Thank you — happy to take questions.”

If time is short, stop at the GitHub link and go straight to Q&A. Keep the appendix slides (13–15) ready for detailed questions.

## Slide 13 — Appendix A — Exam requirement coverage

Use this slide only if asked how the project meets the exam checklist. Read one or two rows, not all twelve.

“Each requirement is backed by something in the repo: three datasets and three input types, six trained models with two compared per modality, single-vs-multimodal ablation on the same 900 test scenarios, held-out test plus supported external_test uploads, a running Streamlit app with four analysis modes, and explicit error and licence analysis. And the constraint: no ChatGPT API, no LLM, no speech-to-text — everything is local.”

## Slide 14 — Appendix B — Q&A cheat sheet

Rehearse these aloud once. Keep each answer under 30 seconds; if the examiner wants depth, open the report or appendix C.

Q: Why not one end-to-end model? — Because the three signals are independent, asynchronous, and have different labels; late fusion lets each modality use its best architecture and degrades gracefully when one drops out.
Q: Why logistic regression? — It is nine inputs to three classes, easy to inspect, trained on 600 validation scenarios, and it beat averaging by 36.6 macro-F1 points because it learns not to trust video/sensors on glass.
Q: Is 74% good enough? — For a FAST_MODE prototype with simulated alignment, it is a credible signal that fusion works; it is not a launch metric. We need field pilots and full training before claiming reliability.
Q: Biggest risk? — Dangerous misses: 63 fire cases predicted normal, and glass→normal 97. Higher fire recall and a dedicated glass-break signal are next.
Q: Is it private? — Yes: no cloud call, no API key, no audio leaves the machine; the optional backup is not implemented in the prototype.
Q: Can it run on a single sense? — Yes: Multimodal, Video, Audio, and Sensors modes share one state machine. Audio-only or sensor-only fire raises CRITICAL; video-only alone stops at WARNING, and the source audio is preserved in the output.
Q: Why D-Fire FAST_MODE? — Laptop GPU budget. Full mode is already coded: 3,000 images, 20 epochs, 640 px; we will report both.
Q: What about ESC-50's licence? — Non-commercial. Commercial launch requires licensed or collected audio.
Q: What is the business model? — Software-only retrofit; free core, paid Pro/Properties hypotheses, OEM licensing; validate in 3 installer pilots.
Q: What would you do with funding? — One engineer-month for full D-Fire, a licensed audio set, and a 50–100 home pilot.

## Slide 15 — Appendix C — ROC / PR and confusion matrix

Only open this slide if asked for detail on ranking or class-level errors.

“On the left, fire-vs-rest ROC and PR for the 900 test scenarios. Logistic fusion gets AUC 0.932 and AP 0.899; average fusion is almost identical at 0.931 and 0.898. Interesting point: ranking is strong even for average fusion, but the thresholded three-class decisions are much worse because glass gets diluted. That is why macro-F1 and the confusion matrix matter more than AUC alone. Best single sense is audio: AUC 0.823, AP 0.782. Video: 0.706 / 0.595; sensors: 0.762 / 0.697.”

“On the right, the 900-scenario confusion matrix: 245 normal correct, 244 of 319 fire correct, 179 of 294 glass correct — 668 correct total. The largest errors are glass→normal 97 and fire→normal 63; then normal→fire 31. Rows are true class, columns predicted.”
