"""Slides 9-15: results, robustness, live demo, close, appendix."""
from __future__ import annotations

from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

from deck_lib import *  # noqa: F401,F403


# --------------------------------------------------------------------------- 09 results
def slide_results(prs):
    slide = base_slide(
        prs, 9,
        eyebrow="06 / EXPERIMENTAL RESULTS & METRICS  ·  PART 1",
        time_label="0:30",
        title="Fusion beats every single sense by 7 points.",
        lede="Same 900 held-out scenarios. The learned combiner turns three partial views into the strongest three-class decision.",
        notes_title="Experimental Results & Metrics — Part 1 (0:30 of 1:00)",
        notes="""
“Here is the headline result. On 900 test scenarios, logistic fusion reaches 74.2% accuracy and a 0.742 macro-F1. The best single modality — audio — is 0.673. That is a 7-point gain from fusion itself, not from a stronger base model.”

“Just as important is what we compare against. Simple averaging of the same three probability vectors collapses to 0.376 macro-F1 and never detects glass break. The average is dragged toward normal by two senses that cannot hear glass at all. The learned combiner fixes that: glass recall rises to 0.609, and fire precision reaches 0.833 with recall 0.765.”

“Look at the per-class recall on the right: normal 0.854, fire 0.765, glass 0.609. It is not perfect — false-alarm rate is 14.6% under the 10% simulated noise — but it is the only configuration that keeps all three classes alive. And the fire-vs-rest ranking is strong: AUC 0.932, AP 0.899, versus 0.823 / 0.782 for the best single sense. The full table and confusion matrix are in the appendix.”

"""
    )

    chart_x, chart_y, chart_w, chart_h = 0.62, 1.98, 6.72, 4.52
    rect(slide, chart_x, chart_y, chart_w, chart_h, fill=WHITE, line=LINE, lw=0.8, radius=0.16)
    add_text(slide, chart_x + 0.26, chart_y + 0.22, 4.8, 0.22, "3-CLASS TEST MACRO-F1  ·  900 SCENARIOS",
             size=7.8, color=MUTED, bold=True, tracking=1.15)
    pic_fit(slide, ASSETS / "chart_fusion_lift.png", chart_x + 0.22, chart_y + 0.60,
            chart_w - 0.44, 3.58)
    add_text(slide, chart_x + 0.28, chart_y + 4.22, chart_w - 0.56, 0.2,
             "Higher is better. Dotted line = best single modality (audio, 0.673).",
             size=7.8, color=SUBTLE, italic=True)

    kpis = [
        ("ACCURACY", "0.742", "668 / 900 correct", EMBER),
        ("MACRO-F1", "0.742", "balanced across 3 classes", EMBER),
        ("FALSE-ALARM RATE", "0.146", "at 10% false triggers", "#2F6FD6"),
        ("VS BEST SINGLE", "+7.0 pts", "0.742 vs 0.673", TEAL),
    ]
    for i, (label, value, sub, color) in enumerate(kpis):
        x = 7.60 + (i % 2) * 2.60
        y = 1.98 + (i // 2) * 1.24
        rect(slide, x, y, 2.46, 1.12, fill=WHITE, line=LINE, lw=0.8, radius=0.13)
        add_text(slide, x + 0.18, y + 0.14, 2.1, 0.18, label, size=6.8, color=MUTED, bold=True, tracking=1.0)
        add_text(slide, x + 0.18, y + 0.35, 2.12, 0.42, value, size=25.5, color=color,
                 font=F_DISPLAY, bold=True)
        add_text(slide, x + 0.18, y + 0.81, 2.15, 0.2, sub, size=7.6, color=MUTED)

    rect(slide, 7.60, 4.50, 5.06, 1.99, fill=INK, radius=0.14)
    add_text(slide, 7.86, 4.64, 4.5, 0.2, "WHAT FUSION FIXES  ·  PER-CLASS RECALL", size=7.8,
             color=AMBER_BRIGHT, bold=True, tracking=1.1)
    classes = [
        ("Normal", "0.854", "avg fusion keeps normal but over-alerts", TEAL, 0.854),
        ("Fire / smoke", "0.765", "precision 0.833 · 244 of 319 caught", EMBER, 0.765),
        ("Glass break", "0.609", "average fusion: 0.000 · logistic recovers 179", "#7FB0FF", 0.609),
    ]
    for i, (name, val, sub, color, frac) in enumerate(classes):
        ry = 4.94 + i * 0.49
        add_text(slide, 7.86, ry, 1.42, 0.2, name, size=8.6, color=DARK_TEXT, bold=True)
        add_text(slide, 9.24, ry, 0.58, 0.2, val, size=9.0, color=color, bold=True, align=PP_ALIGN.RIGHT)
        rect(slide, 7.86, ry + 0.25, 4.52, 0.07, fill="#22324A", radius=0.03)
        rect(slide, 7.86, ry + 0.25, max(0.08, 4.52 * frac), 0.07, fill=color, radius=0.03)
        add_text(slide, 9.94, ry + 0.005, 2.45, 0.2, sub, size=6.9, color=DARK_MUTED)

    rect(slide, 0.62, 6.60, 12.10, 0.28, fill=None, radius=0.0)
    add_text(slide, 0.62, 6.62, 12.10, 0.22,
             "Test supports: 287 normal · 319 fire/smoke · 294 glass break   |   Fusion trained on validation only (600 scenarios).",
             size=7.7, color=MUTED)


# --------------------------------------------------------------------------- 10 robustness & limits
def slide_robustness(prs):
    slide = base_slide(
        prs, 10,
        eyebrow="06 / EXPERIMENTAL RESULTS & METRICS  ·  PART 2",
        time_label="0:30",
        title="It degrades gracefully — and we know where it breaks.",
        lede="Stress-test: randomly drop a modality or inject a false trigger. Error analysis shows what to fix before a field pilot.",
        notes_title="Experimental Results & Metrics — Part 2 (0:30 of 1:00)",
        notes="""
“We stress-tested fusion instead of only reporting the clean number. Starting from the 10% operating point, we increased both modality dropout and false triggers together. At 10% noise the logistic fusion holds a 0.740 macro-F1 with a 17.1% false-alarm rate. At 20% it drops to 0.591, and at 30% it falls to 0.431. Simple averaging is already at 0.398 at the nominal setting and ends at 0.236. So the learned fusion is useful, but it is not magic — its advantage erodes as noise grows, and false alarms rise faster than missed detections.”

“Error analysis on the 900 scenarios tells us where the errors come from. 232 errors out of 900. The biggest bucket is glass break predicted as normal — 97 cases. Then fire predicted as normal — 63 cases — which is the dangerous direction. Normal predicted as fire is 31. Corruptions confirm this: audio false triggers caused 57 errors and dropped audio caused 56; video false triggers caused 45.”

“Limitations we are upfront about: the fusion scenarios are real rows but simulated alignment, not synchronized incidents; results are FAST_MODE — 800 images, 8 epochs, 416 pixels; ESC-50 is non-commercial; sensor performance depends on calibration and drift; and video-only mAP50 is 0.40. Those are the first things the next phase fixes.”

"""
    )

    # Left: robustness card
    rect(slide, 0.62, 1.98, 6.12, 4.62, fill=WHITE, line=LINE, lw=0.8, radius=0.16)
    add_text(slide, 0.88, 2.18, 5.6, 0.22, "ROBUSTNESS  ·  MACRO-F1 & FALSE-ALARM RATE UNDER NOISE",
             size=7.7, color=MUTED, bold=True, tracking=1.08)
    pic_fit(slide, ASSETS / "chart_robustness.png", 0.82, 2.48, 5.72, 3.44)
    add_text(slide, 0.88, 5.98, 5.62, 0.44,
             "Logistic fusion at 10% noise: macro-F1 0.740, FAR 0.171.   Simple average at 10%: macro-F1 0.376.",
             size=8.2, color=INK2, line_spacing=1.08)

    # Right top: errors
    rect(slide, 6.94, 1.98, 5.78, 2.34, fill=INK, radius=0.15)
    add_text(slide, 7.20, 2.13, 5.2, 0.2, "ERROR ANALYSIS  ·  668 CORRECT / 232 ERRORS", size=7.8,
             color=AMBER_BRIGHT, bold=True, tracking=1.05)
    errors = [
        ("Glass break → Normal", "97", "audio missed it; other senses have no glass signal", "#7FB0FF"),
        ("Fire / smoke → Normal", "63", "the dangerous miss — needs higher fire recall", EMBER_BRIGHT),
        ("Normal → Fire / smoke", "31", "costly false alarm; drives the FAR", AMBER_BRIGHT),
        ("Other confusions", "41", "glass→fire 18 · fire→glass 12 · normal→glass 11", DARK_MUTED),
    ]
    for i, (name, val, sub, color) in enumerate(errors):
        yy = 2.43 + i * 0.44
        add_text(slide, 7.20, yy, 2.55, 0.24, name, size=9.0, color=DARK_TEXT, bold=True)
        add_text(slide, 9.78, yy, 0.52, 0.24, val, size=11.2, color=color, bold=True, align=PP_ALIGN.RIGHT)
        add_text(slide, 10.38, yy + 0.015, 2.12, 0.34, sub, size=6.9, color=DARK_MUTED, line_spacing=1.0)

    # Right bottom: limits / risks
    rect(slide, 6.94, 4.46, 5.78, 2.14, fill=WARM_CARD, line=WARM_LINE, lw=0.9, radius=0.14)
    add_text(slide, 7.20, 4.60, 5.2, 0.2, "LIMITATIONS & RISKS  ·  WHAT WE DO NOT CLAIM", size=7.8,
             color=EMBER, bold=True, tracking=1.05)
    limits = [
        ("Simulated alignment", "real rows, but not synchronized incidents"),
        ("FAST_MODE prototype", "800 images · 8 epochs · 416 px; full path coded"),
        ("Data licences", "ESC-50 is non-commercial; sensor terms must be cleared"),
        ("Drift & calibration", "sensor RF collapses under shift (0.899 → 0.431 max)"),
    ]
    for i, (head, body) in enumerate(limits):
        yy = 4.88 + i * 0.40
        oval(slide, 7.21, yy + 0.065, 0.075, 0.075, EMBER)
        add_rich(slide, 7.38, yy, 5.12, 0.36, [{"runs": [
            (head + " — ", {"color": INK, "bold": True}),
            (body, {"color": INK2}),
        ]}], size=8.1, line_spacing=1.0)


# --------------------------------------------------------------------------- 11 live demo
def slide_demo(prs):
    slide = base_slide(
        prs, 11,
        eyebrow="07 / LIVE DEMO",
        time_label="3:00",
        title="From quiet room to siren in eight seconds.",
        lede="The real Streamlit app running the local pipeline on a 12-second held-out clip: Multimodal mode, 12 frames, 2 alerts, annotated MP4 with original audio + alerts. Video, Audio, and Sensors modes run each sense alone.",
        notes_title="Live Demo — 3:00",
        notes="""
Timing: about 30 seconds setup, 60 seconds run, 30 seconds evidence, 20 seconds optional single-sense check, 40 seconds narration and bridge — 3 minutes total.

“I will run the exact command from the README: streamlit run app.py. The sidebar has four analysis modes: Multimodal, Video, Audio, and Sensors. I keep the default Multimodal, choose demo/demo_fire.mp4, and set stride 5 and smoothing 3 to match the saved evidence. The original video plays with its own sound while the pipeline analyzes it. The clip is 12 seconds, 960 by 540, built from held-out test frames selected only by video score — never for metrics or tuning.”

Run it. “At the start the state is NORMAL. Around five seconds the detector sees fire and smoke; unconfirmed video evidence raises WARNING and plays the warning beep — fused fire probability 0.518. Nothing is confirmed by audio or sensors yet, so it does not scream. Around eight seconds the audio and sensor evidence arrives; the fused fire probability jumps to 0.932 and the state escalates to CRITICAL with the siren. The event log records both transitions, and the siren repeats every two seconds while CRITICAL persists.”

Open the saved evidence: “Every Multimodal or Video run writes an annotated H.264/AAC MP4 with the original audio kept and the alert tones mixed in — that is results/demo_output.mp4. You can see the bounding boxes, the alert banner, and the timeline. The smoke test recorded 12 frames, 2 alerts, audio and sensors available, mux_error = None.”

Optional single-sense check: “The same app can isolate one sense. Audio mode on an ESC-50 siren clip detected CRITICAL at 2.0 s, played the original clip alongside the analysis, and saved a WAV with the clip plus siren. Sensors mode on the demo CSV detects CRITICAL at 10.0 s from the 13 sensor channels. Video mode alone stays at WARNING because no second sense confirms the fire.”

Fallback: if the live app is slow or the room network blocks localhost, play results/demo_output.mp4 and show results/app_screenshot.png. Do not restart the app mid-demo; point to the saved MP4 and continue.

Then bridge: “That is the product loop: three senses, four ways to run them, one state machine, one evidence file — all local.”

"""
    )

    # Left: annotation / screenshot
    rect(slide, 0.62, 1.98, 7.45, 4.62, fill=INK, radius=0.16)
    add_text(slide, 0.90, 2.14, 5.2, 0.2, "SAVED EVIDENCE  ·  results/demo_output.mp4  ·  CRITICAL FRAME",
             size=7.7, color=AMBER_BRIGHT, bold=True, tracking=1.05)
    with __import__("PIL.Image").Image.open(ASSETS / "demo_frame_fire.png") as fr:
        fw, fh = fr.size
    pic_fit(slide, ASSETS / "demo_frame_fire.png", 0.90, 2.46, 6.88, 3.55)
    add_text(slide, 0.90, 6.10, 6.88, 0.28,
             "12 frames processed  ·  alerts = 2  ·  NORMAL → WARNING @ 5.0 s  →  CRITICAL @ 8.0 s",
             size=8.1, color=DARK_TEXT, bold=True)
    add_text(slide, 0.90, 6.36, 6.88, 0.2,
             "H.264/AAC keeps original audio + warning beep + siren  ·  mux_error = None  ·  Streamlit + local pipeline",
             size=7.3, color=DARK_MUTED)

    # Right: run of show
    rect(slide, 8.34, 1.98, 4.38, 2.62, fill=WHITE, line=LINE, lw=0.8, radius=0.15)
    add_text(slide, 8.58, 2.14, 3.8, 0.2, "RUN OF SHOW  ·  3:00", size=7.8, color=EMBER, bold=True, tracking=1.1)
    steps = [
        ("0:00", "Launch app", "streamlit run app.py"),
        ("0:20", "Start demo clip", "Multimodal · stride 5 · smooth 3"),
        ("0:35", "WARNING at 5.0 s", "beep · fused_fire 0.518"),
        ("0:50", "CRITICAL at 8.0 s", "siren · fused_fire 0.932"),
        ("1:20", "Show evidence MP4", "original audio + boxes + log"),
        ("1:50", "Optional single-sense", "Audio / Sensors / Video"),
        ("2:10", "Bridge to close", "what the product proves"),
    ]
    for i, (t, head, sub) in enumerate(steps):
        yy = 2.44 + i * 0.30
        add_text(slide, 8.58, yy, 0.52, 0.2, t, size=8.3, color=EMBER, bold=True)
        add_text(slide, 9.16, yy, 1.72, 0.2, head, size=8.4, color=INK, bold=True)
        add_text(slide, 10.86, yy, 1.70, 0.2, sub, size=7.0, color=MUTED)

    rect(slide, 8.34, 4.78, 4.38, 1.82, fill=CARD_DARK, line=CARD_DARK_LINE, radius=0.15)
    add_text(slide, 8.58, 4.93, 3.8, 0.2, "FALLBACK IF THE LIVE APP STALLS", size=7.8, color=AMBER_BRIGHT,
             bold=True, tracking=1.0)
    add_text(slide, 8.58, 5.16, 3.86, 0.96,
             "1.  Play results/demo_output.mp4 — it is the real recorded output.\n"
             "2.  Show results/app_screenshot.png — live Streamlit state.\n"
             "3.  Keep narrating: 3 senses → 2 alerts → 1 evidence file.",
             size=8.5, color=DARK_TEXT, line_spacing=1.12, space_after=3)
    add_text(slide, 8.58, 6.20, 3.8, 0.22, "Never debug live; switch to evidence and continue.",
             size=7.5, color=DARK_MUTED, italic=True)

    rect(slide, 0.62, 6.70, 12.10, 0.22, fill=None, radius=0.0)
    add_text(slide, 0.62, 6.70, 12.10, 0.2,
             "Demo clip was assembled from held-out test frames chosen illustratively by video score — never used for metrics or tuning.",
             size=7.4, color=SUBTLE)


# --------------------------------------------------------------------------- 12 close
def slide_close(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, image=ASSETS / "bg_dark.png", color=INK)
    add_text(slide, LM, 0.52, 7.0, 0.24, "08 / THE ASK  ·  WHAT WE BUILT", size=9.0,
             color=AMBER_BRIGHT, bold=True, tracking=1.35)
    add_rich(slide, 0.78, 1.02, 11.8, 1.48, [{"runs": [
        ("Three senses. One early warning. ", {}),
    ], "line_spacing": 0.9}, {"runs": [
        ("Zero cloud.", {"color": MINT}),
    ], "line_spacing": 0.9}], size=48, color=DARK_TEXT, font=F_DISPLAY, bold=True)
    add_text(slide, 0.80, 2.54, 10.6, 0.62,
             "A working local AI guardian — not slideware. Next: real-home pilots and a commercial data path.",
             size=13.2, color=DARK_MUTED, line_spacing=1.12)

    # three proof cards
    proof = [
        ("WORKING SYSTEM", "6 trained models", "3 senses · late fusion · Streamlit UI · H.264/AAC evidence", EMBER_BRIGHT),
        ("MEASURED LIFT", "0.742 macro-F1", "+7.0 pts over the best single sense; all 3 classes detected", AMBER_BRIGHT),
        ("HONEST PATH", "3 pilot partners", "full D-Fire mode · licensed audio data · field validation", MINT),
    ]
    for i, (tag, big, body, color) in enumerate(proof):
        x = 0.78 + i * 3.98
        rect(slide, x, 3.52, 3.74, 1.72, fill=CARD_DARK, line=CARD_DARK_LINE, lw=1.0, radius=0.16)
        add_text(slide, x + 0.24, 3.70, 3.25, 0.2, tag, size=7.4, color=color, bold=True, tracking=1.1)
        add_text(slide, x + 0.24, 3.98, 3.28, 0.42, big, size=21.5, color=DARK_TEXT, font=F_DISPLAY, bold=True)
        add_text(slide, x + 0.24, 4.48, 3.25, 0.58, body, size=8.6, color=DARK_MUTED, line_spacing=1.08)

    # ask strip
    rect(slide, 0.78, 5.52, 11.78, 0.78, fill="#1A2130", line="#6B4638", lw=1.0, radius=0.14)
    add_text(slide, 1.02, 5.68, 1.2, 0.24, "THE ASK", size=8.4, color=AMBER_BRIGHT, bold=True, tracking=1.2)
    add_rich(slide, 1.92, 5.67, 10.4, 0.46, [{"runs": [
        ("3 installer pilots  ·  50–100 homes  ", {"color": DARK_TEXT, "bold": True}),
        ("to validate pricing, false-alarm tolerance, and field drift.", {"color": DARK_MUTED}),
    ]}], size=11.5, anchor=MSO_ANCHOR.MIDDLE)

    add_text(slide, 0.78, 6.66, 5.8, 0.26, "THANK YOU  ·  QUESTIONS", size=9.0, color=DARK_TEXT,
             bold=True, tracking=1.2)
    add_text(slide, 6.30, 6.64, 6.28, 0.28, "github.com/Arkariss/smart-home-guardian", size=11.2,
             color=AMBER_BRIGHT, bold=True, align=PP_ALIGN.RIGHT)
    footer(slide, 12, dark=True)
    add_notes(slide, 12, "Close & The Ask — 0:20", """
“To close: Smart Home Guardian is six trained models, three independent senses, one local decision, and a measured seven-point lift over the best single sense — with no cloud, no LLM, and no speech-to-text.”

“We are not claiming a finished commercial product. We are asking for three installer pilot partners and 50 to 100 homes to validate the two things a prototype cannot: real false-alarm tolerance and field drift. The full code, notebooks, results, and this deck are public at the GitHub link. Thank you — happy to take questions.”

If time is short, stop at the GitHub link and go straight to Q&A. Keep the appendix slides (13–15) ready for detailed questions.
""")


# --------------------------------------------------------------------------- 13 appendix: checklist
def slide_checklist(prs):
    slide = base_slide(
        prs, 13,
        eyebrow="APPENDIX A  ·  EXAM COVERAGE",
        time_label="Q&A",
        title="Every requirement maps to evidence you can open.",
        lede="Final Exam_App_AI checklist — each item points to a slide, notebook, result file, or running artifact in the repository.",
        notes_title="Appendix A — Exam requirement coverage",
        notes="""
Use this slide only if asked how the project meets the exam checklist. Read one or two rows, not all twelve.

“Each requirement is backed by something in the repo: three datasets and three input types, six trained models with two compared per modality, single-vs-multimodal ablation on the same 900 test scenarios, held-out test plus supported external_test uploads, a running Streamlit app with four analysis modes, and explicit error and licence analysis. And the constraint: no ChatGPT API, no LLM, no speech-to-text — everything is local.”

"""
    )

    items = [
        ("Real user & business problem", "Slides 2 & 4 · problem, segments, revenue hypotheses"),
        ("≥3 independent input types", "Video · non-speech audio · IoT sensors (slides 5–6)"),
        ("≥2 different AI methods", "YOLOv8n/s · SVM vs CNN · RF vs GB · logistic vs average"),
        ("AI modules integrated in one task", "3-class late fusion + shared pipeline (slides 3, 6, 8)"),
        ("Own training / fine-tuning", "All 6 models trained or fine-tuned; notebooks 01–04"),
        ("≥2 models compared by metrics", "Val + test tables for every modality (slide 7, results/*.csv)"),
        ("Multimodal vs single baseline", "900-scenario fusion ablation (slides 9, 15)"),
        ("Working application interface", "Streamlit app · 4 modes (fused or single-sense) · H.264/AAC evidence (slides 1, 11)"),
        ("Testing on new data", "Untouched test splits + data/external_test/ + noise stress"),
        ("Error, limitation & risk analysis", "Error buckets, robustness curve, licence & drift risks (slide 10)"),
        ("Target audience & business model", "B2C / B2B / OEM, pricing hypotheses, GTM (slide 4)"),
        ("Code, README, report, presentation", "Public GitHub repo · README.md · report/ · presentation/"),
    ]
    for i, (req, proof) in enumerate(items):
        col, row = i // 6, i % 6
        x = 0.62 + col * 6.13
        y = 1.99 + row * 0.71
        rect(slide, x, y, 5.96, 0.61, fill=WHITE, line=LINE, lw=0.7, radius=0.11)
        oval(slide, x + 0.16, y + 0.205, 0.19, 0.19, TEAL)
        add_text(slide, x + 0.16, y + 0.205, 0.19, 0.19, "✓", size=8.0, color=WHITE, bold=True,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        add_text(slide, x + 0.46, y + 0.09, 5.3, 0.2, req, size=9.4, color=INK, bold=True)
        add_text(slide, x + 0.46, y + 0.32, 5.3, 0.2, proof, size=7.7, color=MUTED)

    rect(slide, 0.62, 6.36, 12.10, 0.42, fill=INK, radius=0.1)
    add_rich(slide, 0.88, 6.36, 11.6, 0.42, [{"runs": [
        ("HARD CONSTRAINT MET    ", {"color": MINT, "bold": True, "size": 8.0, "tracking": 1.0}),
        ("No ChatGPT / external AI API  ·  No LLM  ·  No speech-to-text or Whisper  ·  100% local inference",
         {"color": DARK_TEXT, "size": 9.0}),
    ]}], anchor=MSO_ANCHOR.MIDDLE)


# --------------------------------------------------------------------------- 14 appendix: Q&A
def slide_qa(prs):
    slide = base_slide(
        prs, 14,
        eyebrow="APPENDIX B  ·  Q&A CHEAT SHEET",
        time_label="Q&A",
        title="Short answers to the questions a jury will ask.",
        lede="Lead with the number, add one caveat, stop talking. Full tables are in the report and results/.",
        notes_title="Appendix B — Q&A cheat sheet",
        notes="""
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

"""
    )

    qa = [
        ("Why not one end-to-end model?", "Three asynchronous signals with different labels. Late fusion lets each use its best model and fall back when one drops.", EMBER),
        ("Why logistic fusion over averaging?", "It learns per-class trust: glass exists only in audio. 0.742 vs 0.376 macro-F1; average glass recall is 0.000.", AMBER),
        ("Is 0.742 good enough?", "It is a FAST_MODE prototype result on simulated alignment — evidence the fusion works, not a launch claim.", TEAL),
        ("What is the biggest risk?", "Dangerous misses: 63 fire→normal and 97 glass→normal. Field reliability needs full training and pilots.", "#2F6FD6"),
        ("Is it really private?", "Yes. No cloud call, no API key, no LLM, no speech-to-text; audio and video stay on the local machine.", TEAL),
        ("Can one sense run on its own?", "Yes. Multimodal, Video, Audio and Sensors modes share one state machine. Audio- or sensor-only fire raises CRITICAL; video alone stops at WARNING. Original audio is kept.", AMBER),
        ("What about the data licences?", "D-Fire core CC0, ESC-50 CC BY-NC 3.0 (non-commercial), sensor terms unclear. Commercial use needs licensed audio.", EMBER),
        ("What would you do next?", "Full D-Fire (3,000 imgs, 20 epochs, 640 px), licensed audio, 50–100 home pilot, then OEM conversations.", "#2F6FD6"),
    ]
    for i, (q, a, color) in enumerate(qa):
        col, row = i % 2, i // 2
        x = 0.62 + col * 6.13
        y = 1.99 + row * 1.16
        rect(slide, x, y, 5.96, 1.04, fill=WHITE, line=LINE, lw=0.7, radius=0.12)
        rect(slide, x, y + 0.14, 0.055, 0.76, fill=color, radius=0.025)
        add_text(slide, x + 0.22, y + 0.13, 5.55, 0.24, q, size=9.8, color=INK, bold=True)
        add_text(slide, x + 0.22, y + 0.41, 5.52, 0.56, a, size=8.3, color=INK2, line_spacing=1.08)

    add_text(slide, 0.62, 6.62, 12.10, 0.22,
             "If you do not know: say so, point to the measured result, and offer the report section. Never improvise a number.",
             size=7.8, color=MUTED, italic=True)


# --------------------------------------------------------------------------- 15 appendix: curves & confusion
def slide_curves(prs):
    slide = base_slide(
        prs, 15,
        eyebrow="APPENDIX C  ·  ROC / PR & CONFUSION MATRIX",
        time_label="Q&A",
        title="The full picture behind the headline numbers.",
        lede="Fire-vs-rest ranking is strong for every fusion variant; the confusion matrix shows where the remaining errors sit.",
        notes_title="Appendix C — ROC / PR and confusion matrix",
        notes="""
Only open this slide if asked for detail on ranking or class-level errors.

“On the left, fire-vs-rest ROC and PR for the 900 test scenarios. Logistic fusion gets AUC 0.932 and AP 0.899; average fusion is almost identical at 0.931 and 0.898. Interesting point: ranking is strong even for average fusion, but the thresholded three-class decisions are much worse because glass gets diluted. That is why macro-F1 and the confusion matrix matter more than AUC alone. Best single sense is audio: AUC 0.823, AP 0.782. Video: 0.706 / 0.595; sensors: 0.762 / 0.697.”

“On the right, the 900-scenario confusion matrix: 245 normal correct, 244 of 319 fire correct, 179 of 294 glass correct — 668 correct total. The largest errors are glass→normal 97 and fire→normal 63; then normal→fire 31. Rows are true class, columns predicted.”

"""
    )

    rect(slide, 0.62, 1.98, 8.28, 4.12, fill=WHITE, line=LINE, lw=0.8, radius=0.16)
    add_text(slide, 0.88, 2.14, 7.7, 0.2, "FIRE-VS-REST ROC & PRECISION–RECALL  ·  900 SCENARIOS",
             size=7.8, color=MUTED, bold=True, tracking=1.05)
    pic_fit(slide, ASSETS / "chart_roc_pr.png", 0.80, 2.42, 7.92, 3.52)

    rect(slide, 9.12, 1.98, 3.60, 4.12, fill=WHITE, line=LINE, lw=0.8, radius=0.16)
    add_text(slide, 9.34, 2.14, 3.18, 0.2, "FUSION CONFUSION  ·  ROWS = TRUE", size=7.6, color=MUTED,
             bold=True, tracking=1.0)
    pic_fit(slide, ASSETS / "chart_confusion.png", 9.30, 2.46, 3.24, 2.86)
    add_text(slide, 9.34, 5.50, 3.18, 0.42, "668 correct · 232 errors\nMacro-F1 0.742 · accuracy 0.742",
             size=8.2, color=INK2, bold=True, line_spacing=1.12, align=PP_ALIGN.CENTER)

    rect(slide, 0.62, 6.24, 12.10, 0.54, fill=INK, radius=0.12)
    add_rich(slide, 0.88, 6.24, 11.6, 0.54, [{"runs": [
        ("RANKING    ", {"color": AMBER_BRIGHT, "bold": True, "size": 7.8, "tracking": 1.0}),
        ("Logistic  AUC 0.932 / AP 0.899  ·  Average 0.931 / 0.898  ·  Audio 0.823 / 0.782  ·  Sensors 0.762 / 0.697  ·  Video 0.706 / 0.595",
         {"color": DARK_TEXT, "size": 8.5}),
    ]}], anchor=MSO_ANCHOR.MIDDLE)
