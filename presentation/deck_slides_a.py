"""Slides 1-8: cover, problem, solution, business, data, architecture, models, fusion."""
from __future__ import annotations

from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

from deck_lib import *  # noqa: F401,F403


# --------------------------------------------------------------------------- 01 cover
def slide_cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, image=ASSETS / "bg_dark.png", color=INK)
    rect(slide, 0.78, 0.58, 4.44, 0.38, fill="#162235", line="#2D3E58", radius=0.19)
    add_text(slide, 0.96, 0.655, 4.1, 0.22, "APPLIED AI FINAL PROJECT  ·  STARTUP PITCH", size=8.5,
             color=AMBER_BRIGHT, bold=True, tracking=1.35)
    add_rich(slide, 0.74, 1.16, 7.6, 2.05, [
        {"runs": [("Smart Home", {})], "line_spacing": 0.86},
        {"runs": [("Guardian", {}), (".", {"color": EMBER_BRIGHT})], "line_spacing": 0.86},
    ], size=74, color=DARK_TEXT, font=F_DISPLAY, bold=True)
    add_rich(slide, 0.78, 3.24, 7.25, 0.45, [{"runs": [
        ("Three senses.", {"color": DARK_TEXT}),
        (" One early warning.", {"color": "#D7E0ED"}),
        (" Zero cloud.", {"color": MINT}),
    ]}], size=21, color=DARK_TEXT, font=F_BODY, bold=True)
    add_text(slide, 0.78, 3.88, 6.55, 0.72,
             "A privacy-first, local AI guardian for fire, smoke, and glass break — "
             "built from three independent senses.", size=13.5, color=DARK_MUTED, line_spacing=1.13)

    stats = [("3", "INDEPENDENT\nSENSES", EMBER_BRIGHT),
             ("6", "TRAINED\nMODELS", AMBER_BRIGHT),
             ("0", "EXTERNAL AI\nAPIs", MINT)]
    for i, (num, label, color) in enumerate(stats):
        x = 0.78 + i * 1.86
        add_text(slide, x, 4.88, 1.7, 0.5, num, size=31, color=color, font=F_DISPLAY, bold=True)
        add_text(slide, x, 5.45, 1.7, 0.55, label, size=7.8, color="#8FA1BA", bold=True,
                 tracking=1.0, line_spacing=1.15)
        if i < 2:
            hline(slide, x + 1.66, 4.98, x + 1.66, 5.92, color="#263752", lw=0.8)

    add_text(slide, 0.78, 6.36, 6.6, 0.24, "5-MINUTE PITCH   ·   LIVE DEMO   ·   Q&A", size=8.6,
             color="#8FA1BA", bold=True, tracking=1.2)
    add_text(slide, 0.78, 6.66, 6.6, 0.28, "github.com/Arkariss/smart-home-guardian", size=11.5,
             color=AMBER_BRIGHT, bold=True)

    rect(slide, 8.16, 0.72, 4.72, 5.73, fill="#0F1B2C", line="#2B3E5A", lw=1.0, radius=0.22)
    add_text(slide, 8.42, 0.98, 4.2, 0.22, "LIVE ALERT  ·  STREAMLIT PROTOTYPE", size=8.0,
             color=AMBER_BRIGHT, bold=True, tracking=1.3)
    pic_fit(slide, ASSETS / "app_closeup.png", 8.42, 1.30, 4.2, 3.58)
    pill(slide, 8.42, 5.05, 1.22, 0.36, "NORMAL", fill="#12352F", color=MINT, border="#1E5C50",
         size=8.0, tracking=0.6)
    pill(slide, 9.74, 5.05, 1.28, 0.36, "WARNING", fill="#3A2A12", color=AMBER_BRIGHT,
         border="#6B4C1E", size=8.0, tracking=0.6)
    pill(slide, 11.12, 5.05, 1.50, 0.36, "CRITICAL", fill=EMBER, color=WHITE, size=8.0, tracking=0.6)
    add_text(slide, 8.42, 5.58, 4.2, 0.28, "Beep at 5.0 s   →   siren at 8.0 s", size=11.0,
             color=DARK_TEXT, bold=True)
    add_text(slide, 8.42, 5.92, 4.2, 0.42,
             "Verified demo: 12 frames · 2 alerts · H.264/AAC output · mux_error = None",
             size=8.0, color=DARK_MUTED, line_spacing=1.06)
    footer(slide, 1, dark=True)
    add_notes(slide, 1, "Cover — 0:15 (bridge into pitch)", """
Open with the product, not the methodology: “A smoke alarm hears smoke. A camera sees flame. A microphone hears glass. In most homes these senses never talk to each other. Smart Home Guardian is the local AI layer that fuses all three into one early warning — and it never sends your home to the cloud.”

Then set the frame for the room: this is a 5-minute pitch followed by a 3-minute live demo and Q&A. The deck follows the exam timing exactly: Problem, Solution, Target Audience & Business Model, Dataset & System Architecture, AI Models & Methodology, Experimental Results & Metrics, Live Demo, Individual Questions. Point at the real screenshot on the right: it was captured from our running Streamlit app on a verified demo run. The code and evidence live at the GitHub link at the bottom.
""")


# --------------------------------------------------------------------------- 02 problem
def slide_problem(prs):
    slide = base_slide(
        prs, 2,
        eyebrow="01 / PROBLEM",
        time_label="0:30",
        title="A smoke alarm hears one signal. A home has three.",
        lede="Homes already have cameras, microphones, and sensors. Today's alarms use one sense at a time — and each one has a blind spot.",
        notes_title="Problem — 0:30",
        notes="""
“Today's home safety is single-sense. A smoke detector does not hear glass break; a camera cannot smell smoke; a microphone gets confused by a TV. Look at our own held-out results: video-only gets a macro-F1 of 0.30 and never detects glass; audio is strongest at 0.67 but still misses fire and carries a 12% false-alarm rate; a strong sensor model reaches 0.90 on its own data, but it is binary — it cannot detect glass at all and drifts across time.”

“So the problem is not that sensors are missing. The problem is that each one only sees a piece of the incident — and a late alarm costs as much as a false one.”

Key message to land: no single modality is enough for a three-class safety decision.
""")
    cards = [
        dict(x=0.62, color=EMBER, tint="#FDEDE7", tag="CAMERA", title="Sees flame and smoke.",
             body="Can't hear glass break — and steam, fog, or a sunset can look like fire.",
             metric="0.298", sub="3-class test macro-F1 · glass recall 0.000"),
        dict(x=4.74, color=TEAL, tint="#E4F5F1", tag="MICROPHONE", title="Hears fire and glass.",
             body="Strongest single sense, but it misses smoke and gets fooled by TVs, alarms and household knocks.",
             metric="0.673", sub="3-class test macro-F1 · best single sense"),
        dict(x=8.86, color="#2F6FD6", tint="#E8F0FE", tag="SMOKE SENSOR", title="Reads smoke and gas.",
             body="13 IoT channels, but a binary target, drift over time — and completely blind to broken glass.",
             metric="0.444", sub="3-class test macro-F1 · glass recall 0.000"),
    ]
    for c in cards:
        x, y, w, h = c["x"], 2.08, 3.86, 3.36
        rect(slide, x, y, w, h, fill=WHITE, line=LINE, lw=0.8, radius=0.16)
        pill(slide, x + 0.26, y + 0.26, 1.18 if c["tag"] != "SMOKE SENSOR" else 1.42, 0.29,
             c["tag"], fill=c["tint"], color=c["color"], size=7.6, tracking=0.8)
        add_text(slide, x + 0.26, y + 0.68, w - 0.52, 0.4, c["title"], size=19.5,
                 color=INK, font=F_DISPLAY, bold=True)
        add_text(slide, x + 0.26, y + 1.14, w - 0.52, 0.82, c["body"], size=10.4,
                 color=INK2, line_spacing=1.14)
        hline(slide, x + 0.26, y + 2.10, x + w - 0.26, y + 2.10, color=LINE, lw=0.8)
        add_text(slide, x + 0.26, y + 2.23, w - 0.52, 0.2, "IN OUR SINGLE-MODALITY TEST",
                 size=7.2, color=MUTED, bold=True, tracking=1.1)
        add_text(slide, x + 0.26, y + 2.44, w - 0.52, 0.45, c["metric"], size=28,
                 color=c["color"], font=F_DISPLAY, bold=True)
        add_text(slide, x + 0.26, y + 2.92, w - 0.52, 0.25, c["sub"], size=8.6, color=MUTED)

    rect(slide, 0.62, 5.64, 12.10, 0.86, fill=INK, radius=0.14)
    add_text(slide, 0.92, 5.94, 1.4, 0.24, "THE INSIGHT", size=8.4, color=AMBER_BRIGHT,
             bold=True, tracking=1.3)
    add_text(slide, 2.32, 5.84, 10.1, 0.46,
             "No single sense is enough — and a late alarm is as expensive as a false one.",
             size=16.5, color=DARK_TEXT, font=F_DISPLAY, bold=True, anchor=MSO_ANCHOR.MIDDLE)


# --------------------------------------------------------------------------- 03 solution
def slide_solution(prs):
    slide = base_slide(
        prs, 3,
        eyebrow="02 / SOLUTION",
        time_label="0:30",
        title="One local guardian that fuses what each sense misses.",
        lede="Smart Home Guardian turns video, non-speech audio, and IoT sensors into one three-class decision — locally, in real time.",
        notes_title="Solution — 0:30",
        notes="""
“Smart Home Guardian is a local fusion layer. We do not ask people to buy new hardware. We take three signals they already have: video frames, microphone audio, and smoke-sensor readings.”

Point across the flow: “Three very different models each produce the same thing — a three-class probability vector over normal, fire-smoke, and glass-break. Our late-fusion layer combines those nine numbers into one decision.”

“The product behaviour is deliberately simple: a normal state stays quiet; unconfirmed video fire raises WARNING with a beep; if audio or sensors confirm, it escalates to CRITICAL with a siren. Each sense can also run standalone in the app: audio-only fire or glass break raises CRITICAL with the siren, and a standalone sensor CSV raises CRITICAL too. The original soundtrack of the source video or audio plays alongside the analysis and is preserved in the saved output, mixed with the alert tones. Everything runs on the local machine: no cloud, no LLM, no speech-to-text.”
""")
    # Layer 1: three modality cards
    mods = [
        ("01  ·  VIDEO", "YOLOv8n detects fire & smoke", EMBER),
        ("02  ·  AUDIO", "MFCC + SVM hears fire, alarms, glass", TEAL),
        ("03  ·  SENSORS", "Random Forest reads 13 IoT channels", "#2F6FD6"),
    ]
    for i, (tag, text, color) in enumerate(mods):
        x = 0.62 + i * 4.12
        rect(slide, x, 1.98, 3.86, 0.84, fill=WHITE, line=LINE, lw=0.8, radius=0.13)
        add_text(slide, x + 0.22, 2.09, 3.4, 0.2, tag, size=7.6, color=color, bold=True, tracking=1.2)
        add_text(slide, x + 0.22, 2.34, 3.46, 0.32, text, size=10.4, color=INK, bold=True)
    for cx in (2.55, 6.67, 10.79):
        arrow(slide, cx, 2.86, cx, 3.06, color=SLATE, lw=1.3)

    # Layer 2: fusion engine
    rect(slide, 0.62, 3.10, 12.10, 0.94, fill=INK, radius=0.14)
    add_text(slide, 0.90, 3.23, 1.3, 0.2, "LATE FUSION", size=8.2, color=AMBER_BRIGHT, bold=True, tracking=1.25)
    add_text(slide, 0.90, 3.43, 3.9, 0.42, "9 probabilities → 3 class scores", size=16.5,
             color=DARK_TEXT, font=F_DISPLAY, bold=True)
    add_text(slide, 4.56, 3.25, 4.65, 0.62,
             "LogisticRegression trained on validation scenarios only. If one sense goes dark, "
             "fall back to the average of the available vectors.",
             size=9.1, color=DARK_MUTED, line_spacing=1.07, anchor=MSO_ANCHOR.MIDDLE)
    pill(slide, 9.55, 3.37, 2.88, 0.40, "Missing sense  →  graceful fallback", fill="#1D2D44",
         color=MINT, border="#2D4664", size=8.3)

    # Layer 3: decision states + evidence
    rect(slide, 0.62, 4.30, 7.62, 1.46, fill=WHITE, line=LINE, lw=0.8, radius=0.14)
    add_text(slide, 0.90, 4.45, 4.0, 0.2, "DECISION STATES", size=8.2, color=MUTED, bold=True, tracking=1.2)
    states = [
        (0.90, 1.65, "NORMAL", "#E4F5F1", "#0A6E5E", "quiet", MUTED),
        (3.07, 1.85, "WARNING", "#FEF3D9", "#946200", "beep · unconfirmed fire", "#8A6A22"),
        (5.44, 2.55, "CRITICAL", EMBER, WHITE, "siren · audio or sensor confirms", "#B23A17"),
    ]
    for sx, sw, label, fill, color, sub, subcolor in states:
        pill(slide, sx, 4.75, sw, 0.45, label, fill=fill, color=color, size=11.2, font=F_BODY,
             tracking=0.5)
        add_text(slide, sx, 5.25, sw, 0.22, sub, size=7.6, color=subcolor, bold=sub == "quiet",
                 align=PP_ALIGN.CENTER)
    arrow(slide, 2.64, 4.975, 2.98, 4.975, color=SLATE, lw=1.3)
    arrow(slide, 5.01, 4.975, 5.35, 4.975, color=SLATE, lw=1.3)

    rect(slide, 8.42, 4.30, 4.30, 1.46, fill=CARD_DARK, line=CARD_DARK_LINE, radius=0.14)
    add_text(slide, 8.66, 4.45, 3.8, 0.2, "EVIDENCE & INTERFACE", size=8.2, color=AMBER_BRIGHT,
             bold=True, tracking=1.2)
    add_text(slide, 8.66, 4.68, 3.8, 0.24, "Streamlit live UI + saved evidence", size=10.6,
             color=DARK_TEXT, bold=True)
    add_text(slide, 8.66, 4.96, 3.8, 0.58,
             "Colored alert banner · live chart · event log · 4 modes: fused or single-sense · H.264/AAC MP4 keeps original audio + beep + siren.",
             size=8.8, color=DARK_MUTED, line_spacing=1.08)

    # Bottom value pills
    values = [
        ("Local-only inference — no cloud, LLM, or STT", TEAL),
        ("Graceful fallback when a sense drops out", AMBER),
        ("H.264/AAC evidence: original audio + alerts", EMBER),
    ]
    for i, (txt, color) in enumerate(values):
        x = 0.62 + i * 4.12
        rect(slide, x, 5.98, 3.86, 0.50, fill=WHITE, line=LINE, lw=0.8, radius=0.25)
        oval(slide, x + 0.20, 6.17, 0.10, 0.10, color)
        add_text(slide, x + 0.38, 6.10, 3.38, 0.26, txt, size=8.9, color=INK2, bold=True,
                 anchor=MSO_ANCHOR.MIDDLE)


# --------------------------------------------------------------------------- 04 business
def slide_business(prs):
    slide = base_slide(
        prs, 4,
        eyebrow="03 / TARGET AUDIENCE & BUSINESS MODEL",
        time_label="1:00",
        title="Retrofit trust into homes that already have sensors.",
        lede="Software-first: no new hardware. Start with worried families, expand through property managers and installer channels.",
        notes_title="Target Audience & Business Model — 1:00",
        notes="""
“Our beachhead is the connected family — especially the sandwich generation: people aged 30 to 55 who worry about parents living alone and already own a camera, a phone, and maybe a smoke sensor. They do not want another gadget; they want fewer blind spots and fewer false alarms.”

“The expansion market is landlords and small multi-family properties, where retrofit safety monitoring is cheaper than rewiring. The channel is security installers and smart-home OEMs who can white-label our fusion layer.”

“The business model is software-first. Guardian Core is free — one local stream, alerts, community edition — to drive adoption and data feedback. Guardian Pro is a consumer subscription hypothesis at around nine dollars per home per month for multi-camera support, health checks, optional encrypted backup, and family notifications. Guardian Properties is a per-unit B2B subscription hypothesis for fleet dashboards and audit logs. OEM/SDK licensing gives integrators our multimodal fusion engine.”

“Go-to-market is installer-led: three pilot partners, 50 to 100 homes, then an OEM channel. One honest caveat: every price on this slide is a hypothesis to validate in those pilots, not measured revenue. Commercial launch also requires replacing or licensing the non-commercial ESC-50 data. Our cost advantage is that we are software-only and run inference on the edge — cloud is optional, not required.”
""")
    add_text(slide, 0.62, 2.00, 5.8, 0.22, "WHO WE SERVE", size=8.4, color=MUTED, bold=True, tracking=1.25)
    add_text(slide, 6.95, 2.00, 5.7, 0.22, "HOW WE MAKE MONEY", size=8.4, color=MUTED, bold=True,
             tracking=1.25)

    segments = [
        ("B2C", "#E4F5F1", "#0A6E5E", "Connected families",
         "Sandwich-generation households with older relatives; existing cameras, phones, and smoke sensors."),
        ("B2B", "#E8F0FE", "#1D4ED8", "Landlords & small properties",
         "Retrofit safety monitoring across multi-family units without rewiring or replacing hardware."),
        ("B2B2B", "#FDEDE7", "#B23A17", "Installers & smart-home OEMs",
         "White-label multimodal fusion layer for security, monitoring, and insurance partners."),
    ]
    for i, (tag, tint, color, title, body) in enumerate(segments):
        y = 2.32 + i * 1.28
        rect(slide, 0.62, y, 6.05, 1.17, fill=WHITE, line=LINE, lw=0.8, radius=0.13)
        pill(slide, 0.84, y + 0.18, 0.84 if tag != "B2B2B" else 0.94, 0.25, tag, fill=tint,
             color=color, size=7.4, tracking=0.6)
        add_text(slide, 1.92 if tag != "B2B2B" else 2.0, y + 0.15, 4.45, 0.3, title, size=12.8,
                 color=INK, font=F_DISPLAY, bold=True)
        add_text(slide, 0.84 if tag != "B2B2B" else 0.84, y + 0.51, 5.58, 0.58, body, size=9.4,
                 color=INK2, line_spacing=1.08)

    rect(slide, 6.95, 2.32, 5.77, 3.73, fill=INK, radius=0.16)
    add_text(slide, 7.22, 2.47, 3.5, 0.2, "REVENUE STREAMS", size=8.0, color=AMBER_BRIGHT,
             bold=True, tracking=1.25)
    add_text(slide, 10.30, 2.47, 2.15, 0.2, "*pricing hypotheses", size=7.4, color=DARK_SUBTLE,
             align=PP_ALIGN.RIGHT)
    revenues = [
        ("Guardian Core", "Free", "Local single-stream app — acquisition & community"),
        ("Guardian Pro", "$9 / home / month*", "Multi-camera, health checks, encrypted backup, family alerts"),
        ("Guardian Properties", "$3 / unit / month*", "Fleet dashboard, audit log & integrations for landlords"),
        ("OEM / SDK licence", "annual per device*", "Embedded fusion layer for security installers"),
    ]
    for i, (name, price, desc) in enumerate(revenues):
        ry = 2.78 + i * 0.76
        add_text(slide, 7.22, ry, 2.45, 0.24, name, size=10.4, color=DARK_TEXT, bold=True)
        add_text(slide, 9.55, ry, 2.90, 0.24, price, size=9.2, color=AMBER_BRIGHT, bold=True,
                 align=PP_ALIGN.RIGHT)
        add_text(slide, 7.22, ry + 0.25, 5.22, 0.25, desc, size=8.4, color=DARK_MUTED)
        hline(slide, 7.22, ry + 0.64, 12.44, ry + 0.64, color="#24324A", lw=0.7)
    add_text(slide, 7.22, 5.75, 5.22, 0.22,
             "Software-only retrofit · edge inference keeps cloud costs optional.",
             size=7.6, color=DARK_SUBTLE, italic=True)

    rect(slide, 0.62, 6.26, 12.10, 0.56, fill=WARM_CARD, line=WARM_LINE, lw=0.8, radius=0.12)
    add_rich(slide, 0.90, 6.26, 11.6, 0.56, [{"runs": [
        ("GO-TO-MARKET   ", {"color": EMBER, "bold": True, "size": 8.2, "tracking": 1.1}),
        ("3 installer pilots  →  50–100 homes  →  OEM channel", {"color": INK, "bold": True, "size": 9.8}),
        ("      ·      WEDGE   ", {"color": EMBER, "bold": True, "size": 8.2, "tracking": 1.1}),
        ("Software-only retrofit on cameras, mics & existing sensors", {"color": INK2, "bold": False, "size": 9.3}),
    ]}], anchor=MSO_ANCHOR.MIDDLE)


# --------------------------------------------------------------------------- 05 datasets
def slide_datasets(prs):
    slide = base_slide(
        prs, 5,
        eyebrow="04 / DATASET & SYSTEM ARCHITECTURE  ·  PART 1",
        time_label="0:30",
        title="Three independent datasets. Zero leakage.",
        lede="Each modality contributes a different kind of evidence. Every split was fixed before modelling — and test stays untouched until the final report.",
        notes_title="Dataset & System Architecture — Part 1 (0:30 of 1:00)",
        notes="""
“Three independent datasets, one per modality, and none of them is speech.”

“Video: D-Fire. The full manifest is 3,000 train, 500 validation, 500 test images with smoke, fire, and hard negatives. Because this is FAST_MODE, we trained on 800, 200, 200; image paths are checked disjoint across splits. Audio: ESC-50, 560 non-speech clips from folds 1–3, 4 and 5 — 336, 112, 112 — mapped from 14 acoustic categories into normal, fire/alarm, and glass-break. No speech, no transcription. Sensors: the IoT smoke dataset, 62,630 rows, 13 channels — temperature, humidity, TVOC, eCO2, PM, pressure and more. Because the global chronological validation block was single-class, we use a documented fallback: chronological 60/20/20 blocks within each class, no shuffling.”

“The rule that matters: test is sacred. It was never used for training, early stopping, model choice, or tuning the noise levels. Seed 42. `data/external_test/` is supported for new uploads; if it is empty, nothing breaks.”
""")
    cards = [
        dict(x=0.62, tag="VIDEO", source="D-Fire", color=EMBER, tint="#FDEDE7", big="3,000 / 500 / 500",
             sub="train / val / test — full manifest",
             bullets=["FAST run used 800 / 200 / 200 images",
                      "Classes: smoke, fire + hard negatives",
                      "Disjoint image paths verified across splits",
                      "Fine-tuning: 8 epochs · 416 px · GPU"],
             foot="Core annotations CC0; upstream sources vary"),
        dict(x=4.74, tag="AUDIO", source="ESC-50", color=TEAL, tint="#E4F5F1", big="560 clips",
             sub="336 / 112 / 112 · folds 1–3 / 4 / 5",
             bullets=["14 non-speech categories → 3 classes",
                      "normal 400 · fire/alarm 120 · glass 40",
                      "2-second windows @ 22,050 Hz",
                      "No speech and no transcription"],
             foot="CC BY-NC 3.0 — non-commercial licence"),
        dict(x=8.86, tag="SENSORS", source="IoT smoke", color="#2F6FD6", tint="#E8F0FE", big="62,630 rows",
             sub="37,577 / 12,526 / 12,527 rows",
             bullets=["13 channels: temp, humidity, TVOC, eCO2, PM, pressure…",
                      "Chronological blocks — no shuffle",
                      "Class-wise 60/20/20 fallback (global val block was single-class)",
                      "Target: Fire Alarm — normal vs fire"],
             foot="Source licence not stated — review before commercial use"),
    ]
    for c in cards:
        x, y, w, h = c["x"], 2.02, 3.86, 3.98
        rect(slide, x, y, w, h, fill=WHITE, line=LINE, lw=0.8, radius=0.16)
        pill(slide, x + 0.24, y + 0.24, 1.02, 0.27, c["tag"], fill=c["tint"], color=c["color"],
             size=7.6, tracking=0.8)
        add_text(slide, x + 1.38, y + 0.29, 2.2, 0.22, c["source"], size=8.0, color=MUTED, bold=True)
        add_text(slide, x + 0.24, y + 0.64, w - 0.48, 0.42, c["big"], size=24, color=INK,
                 font=F_DISPLAY, bold=True)
        add_text(slide, x + 0.24, y + 1.07, w - 0.48, 0.24, c["sub"], size=8.5, color=MUTED)
        hline(slide, x + 0.24, y + 1.38, x + w - 0.24, y + 1.38, color=LINE, lw=0.8)
        for j, b in enumerate(c["bullets"]):
            by = y + 1.52 + j * 0.48
            add_rich(slide, x + 0.24, by, w - 0.48, 0.44, [{"runs": [
                ("•  ", {"color": c["color"], "bold": True}),
                (b, {"color": INK2}),
            ]}], size=8.8, line_spacing=1.0)
        add_text(slide, x + 0.24, y + 3.64, w - 0.48, 0.22, c["foot"], size=7.3, color=SUBTLE)

    rect(slide, 0.62, 6.16, 12.10, 0.58, fill=INK, radius=0.12)
    add_rich(slide, 0.90, 6.16, 11.55, 0.58, [{"runs": [
        ("TEST IS SACRED    ", {"color": AMBER_BRIGHT, "bold": True, "size": 8.4, "tracking": 1.1}),
        ("Never used for training, early stopping, model choice, or noise tuning.   Seed 42.   data/external_test/ supported.",
         {"color": DARK_TEXT, "size": 9.2}),
    ]}], anchor=MSO_ANCHOR.MIDDLE)


# --------------------------------------------------------------------------- 06 architecture (dark)
def slide_architecture(prs):
    slide = base_slide(
        prs, 6,
        eyebrow="04 / DATASET & SYSTEM ARCHITECTURE  ·  PART 2",
        time_label="0:30",
        title="Local by design. Modular by necessity.",
        lede="Three modality engines emit the same three-class vector. Fusion and alerting sit on top — one shared pipeline powers training, evaluation, and the app.",
        dark=True,
        notes_title="Dataset & System Architecture — Part 2 (0:30 of 1:00)",
        notes="""
“Here is the architecture in one picture. Each row is a lane. Video frames go through our fine-tuned YOLOv8n detector; two-second audio windows go through MFCC features and an RBF SVM; 13 sensor channels go through a class-weighted Random Forest. Each engine produces the same contract: a three-class probability vector over normal, fire-smoke, and glass-break.”

“All three vectors meet in late fusion — a logistic regression trained only on validation scenarios. If one modality is missing, the app falls back to the average of whatever is available.”

“On top sits the decision layer: thresholds, temporal smoothing, the warning/critical state machine, alert sounds, and the annotated H.264/AAC evidence file. The same state machine runs each sense standalone in the app — Multimodal, Video, Audio, or Sensors — and the original source audio plays alongside analysis and stays in the saved output. The Streamlit UI is just another caller of the same pipeline — notebooks, evaluation, and app all use `src/`, so there is no train-serve drift.”

“And the boundary: zero external AI APIs, zero speech-to-text, zero cloud calls — everything is local and reproducible.”
""")
    rows = [
        ("VIDEO", EMBER, "D-Fire frames", "YOLOv8n · fine-tuned", "Fire & smoke boxes → max confidence"),
        ("AUDIO", TEAL, "ESC-50 clips", "MFCC + RBF SVM", "2-second windows · 14 categories"),
        ("SENSORS", "#5B9BFF", "IoT sensors", "Random Forest", "13 channels · class-weighted"),
    ]
    ys = [2.02, 3.14, 4.26]
    for (tag, color, inp, model, desc), y in zip(rows, ys):
        # input
        rect(slide, 0.62, y, 2.50, 0.92, fill=CARD_DARK, line=CARD_DARK_LINE, radius=0.12)
        add_text(slide, 0.82, y + 0.13, 2.1, 0.2, tag, size=7.4, color=color if color != "#5B9BFF" else "#7FB0FF",
                 bold=True, tracking=1.25)
        add_text(slide, 0.82, y + 0.37, 2.12, 0.26, inp, size=10.4, color=DARK_TEXT, bold=True)
        add_text(slide, 0.82, y + 0.64, 2.12, 0.2, "test split", size=7.5, color=DARK_SUBTLE)
        # arrow in -> model
        arrow(slide, 3.12, y + 0.46, 3.38, y + 0.46, color="#52657F", lw=1.3)
        # model
        rect(slide, 3.42, y, 3.02, 0.92, fill=CARD_DARK, line=CARD_DARK_LINE, radius=0.12)
        add_text(slide, 3.62, y + 0.13, 2.65, 0.2, "MODEL", size=7.0, color=DARK_SUBTLE, bold=True,
                 tracking=1.2)
        add_text(slide, 3.62, y + 0.35, 2.68, 0.25, model, size=10.4, color=DARK_TEXT, bold=True)
        add_text(slide, 3.62, y + 0.62, 2.68, 0.22, desc, size=7.8, color=DARK_MUTED)
        arrow(slide, 6.44, y + 0.46, 6.70, y + 0.46, color="#52657F", lw=1.3)
        # probability vector
        rect(slide, 6.74, y, 2.08, 0.92, fill=CARD_DARK, line=CARD_DARK_LINE, radius=0.12)
        add_text(slide, 6.92, y + 0.13, 1.8, 0.2, "VECTOR", size=7.0, color=DARK_SUBTLE, bold=True,
                 tracking=1.2)
        add_text(slide, 6.92, y + 0.35, 1.82, 0.25, "p_normal · p_fire · p_glass", size=9.0,
                 color=DARK_TEXT, bold=True)
        add_text(slide, 6.92, y + 0.62, 1.82, 0.22, "same 3-class contract", size=7.5, color=DARK_MUTED)

    # bracket converging vectors into fusion
    bracket_color = "#52657F"
    for y in ys:
        hline(slide, 8.82, y + 0.46, 8.96, y + 0.46, color=bracket_color, lw=1.2)
    hline(slide, 8.96, ys[0] + 0.46, 8.96, ys[2] + 0.46, color=bracket_color, lw=1.2)
    arrow(slide, 8.96, 3.60, 9.22, 3.60, color=AMBER, lw=1.5)

    # fusion card
    rect(slide, 9.22, 2.02, 3.50, 2.20, fill="#1A2130", line="#6B4638", lw=1.0, radius=0.15)
    add_text(slide, 9.46, 2.18, 3.0, 0.2, "LATE FUSION", size=8.2, color=AMBER_BRIGHT, bold=True, tracking=1.25)
    add_text(slide, 9.46, 2.40, 3.05, 0.62, "9 probabilities → 3 classes", size=15.5,
             color=DARK_TEXT, font=F_DISPLAY, bold=True, line_spacing=0.95)
    add_text(slide, 9.46, 3.05, 3.0, 1.0,
             "LogisticRegression trained only on validation scenarios. If a sense goes dark, "
             "the app averages the available vectors.", size=8.8, color=DARK_MUTED, line_spacing=1.10)
    arrow(slide, 10.97, 4.22, 10.97, 4.42, color=AMBER, lw=1.4)

    # output card
    rect(slide, 9.22, 4.46, 3.50, 1.54, fill=CARD_DARK, line=CARD_DARK_LINE, radius=0.14)
    add_text(slide, 9.46, 4.60, 3.0, 0.2, "DECISION & EVIDENCE", size=8.2, color=AMBER_BRIGHT,
             bold=True, tracking=1.2)
    add_text(slide, 9.46, 4.83, 3.05, 0.26, "NORMAL → WARNING → CRITICAL", size=10.4,
             color=DARK_TEXT, bold=True)
    add_text(slide, 9.46, 5.13, 3.04, 0.72,
             "Thresholds + smoothing · alert sounds · 4 modes (fused or single-sense) · original audio + H.264/AAC · Streamlit UI.",
             size=8.6, color=DARK_MUTED, line_spacing=1.10)

    # bottom strip
    rect(slide, 0.62, 6.15, 12.10, 0.52, fill="#0F1A2A", line=CARD_DARK_LINE, radius=0.12)
    add_rich(slide, 0.88, 6.15, 6.95, 0.52, [{"runs": [
        ("ONE SHARED src/ PIPELINE   ", {"color": AMBER_BRIGHT, "bold": True, "size": 8.0, "tracking": 1.0}),
        ("Notebooks, evaluation, and Streamlit call the same inference code — no train/serve drift.",
         {"color": DARK_TEXT, "size": 8.7}),
    ]}], anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 8.00, 6.15, 4.46, 0.52,
             "0 external AI APIs  ·  0 speech-to-text  ·  0 cloud calls", size=8.4, color=MINT,
             bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE, tracking=0.4)


# --------------------------------------------------------------------------- 07 models
def slide_models(prs):
    slide = base_slide(
        prs, 7,
        eyebrow="05 / AI MODELS & METHODOLOGY  ·  PART 1",
        time_label="0:30",
        title="Six trained models. One rule: validation decides.",
        lede="Each modality compared two distinct approaches. The winner was locked on validation before test was opened.",
        notes_title="AI Models & Methodology — Part 1 (0:30 of 1:00)",
        notes="""
“We did not just call a pre-trained API. Six models were trained or fine-tuned, two per modality, under one fixed selection rule: validation decides, test is read once.”

“Video: we fine-tuned YOLOv8n and YOLOv8s on D-Fire with identical data, epochs and image size — 8 epochs at 416 pixels. YOLOv8n wins on validation mAP50, 0.422 versus 0.386, and reaches 0.400 on test; YOLOv8s lands at 0.396. More capacity did not help at this FAST data scale.”

“Audio: MFCC statistics with an RBF SVM against a small three-block CNN on log-mel spectrograms. The SVM wins clearly on validation macro-F1, 0.704 versus 0.549, and on test, 0.760 versus 0.645. On a small non-speech dataset, a simple kernel model beat the CNN.”

“Sensors: Random Forest vs Gradient Boosting. Random Forest holds up at 0.899 test macro-F1; Gradient Boosting collapses to 0.075 because the chronological test block shifts the feature distribution. That is a useful warning about drift.”

“All of this is in FAST_MODE: 800 training images, 8 epochs, 416 pixels. The full-scale path is already coded: 3,000 images, 20 epochs, 640 pixels.”
""")
    cards = [
        dict(x=0.62, label="VIDEO  ·  OBJECT DETECTION", color=EMBER, title="YOLOv8n vs YOLOv8s",
             note="Fine-tuned on D-Fire · 8 epochs · 416 px · GPU",
             win="YOLOv8n", win_metric="val mAP50 0.422  ·  test 0.400",
             lose="YOLOv8s", lose_metric="val 0.386  ·  test 0.396",
             foot="Train time: 401 s (n) · 592 s (s) on RTX 3050 Laptop\nBatch 16 / 8 · validation mAP50 selects the winner"),
        dict(x=4.74, label="AUDIO  ·  NON-SPEECH", color=TEAL, title="MFCC + SVM vs CNN",
             note="2 s windows @ 22.05 kHz · 8 epochs",
             win="MFCC + RBF SVM", win_metric="val 0.704  ·  test 0.760 macro-F1",
             lose="Log-mel 64 + 3-block CNN", lose_metric="val 0.549  ·  test 0.645 macro-F1",
             foot="Train time: 0.14 s (SVM) · 7.3 s (CNN, GPU)\nNo speech, no Whisper, no transcription"),
        dict(x=8.86, label="SENSORS  ·  TABULAR", color="#2F6FD6", title="Random Forest vs GB",
             note="13 channels · chronological split",
             win="Random Forest", win_metric="val 1.000  ·  test 0.899 macro-F1",
             lose="Gradient Boosting", lose_metric="val 0.423  ·  test 0.075 — collapse",
             foot="Median imputation · class-weighted loss\nBinary target: sensor cannot output glass break"),
    ]
    for c in cards:
        x, y, w, h = c["x"], 2.00, 3.86, 3.96
        rect(slide, x, y, w, h, fill=WHITE, line=LINE, lw=0.8, radius=0.16)
        add_text(slide, x + 0.24, y + 0.22, w - 0.48, 0.2, c["label"], size=8.0, color=c["color"],
                 bold=True, tracking=1.1)
        add_text(slide, x + 0.24, y + 0.42, w - 0.48, 0.34, c["title"], size=17.5, color=INK,
                 font=F_DISPLAY, bold=True)
        add_text(slide, x + 0.24, y + 0.78, w - 0.48, 0.24, c["note"], size=8.3, color=MUTED)
        # winner
        rect(slide, x + 0.20, y + 1.08, w - 0.40, 1.06, fill="#FFF2EB", line="#F5D0BF", lw=0.8, radius=0.10)
        add_text(slide, x + 0.34, y + 1.18, 2.45, 0.25, c["win"], size=10.8, color=INK, bold=True)
        pill(slide, x + 2.56, y + 1.17, 0.96, 0.24, "SELECTED", fill="#E4F5F1", color="#0A6E5E",
             size=6.6, tracking=0.6)
        add_text(slide, x + 0.34, y + 1.49, w - 0.64, 0.4, c["win_metric"], size=9.3, color=EMBER,
                 bold=True)
        # loser
        rect(slide, x + 0.20, y + 2.24, w - 0.40, 0.86, fill="#FBF9F5", line=LINE, lw=0.7, radius=0.10)
        add_text(slide, x + 0.34, y + 2.32, w - 0.64, 0.24, c["lose"], size=10.0, color=INK2, bold=True)
        add_text(slide, x + 0.34, y + 2.57, w - 0.64, 0.24, c["lose_metric"], size=8.5, color=MUTED)
        add_text(slide, x + 0.24, y + 3.24, w - 0.48, 0.58, c["foot"], size=7.8, color=MUTED,
                 line_spacing=1.12)

    rect(slide, 0.62, 6.14, 12.10, 0.56, fill=INK, radius=0.12)
    add_rich(slide, 0.90, 6.14, 11.55, 0.56, [{"runs": [
        ("SELECTION RULE    ", {"color": AMBER_BRIGHT, "bold": True, "size": 8.4, "tracking": 1.1}),
        ("Video → validation mAP50  ·  Audio + sensors → validation macro-F1  ·  Test read once, for reporting only.",
         {"color": DARK_TEXT, "size": 9.2}),
    ]}], anchor=MSO_ANCHOR.MIDDLE)


# --------------------------------------------------------------------------- 08 fusion methodology
def slide_fusion_method(prs):
    slide = base_slide(
        prs, 8,
        eyebrow="05 / AI MODELS & METHODOLOGY  ·  PART 2",
        time_label="0:30",
        title="Late fusion turns three partial answers into one decision.",
        lede="Each modality emits a three-class vector. We compare a naive average against a small meta-classifier that learns who to trust.",
        notes_title="AI Models & Methodology — Part 2 (0:30 of 1:00)",
        notes="""
“Every modality outputs probabilities for normal, fire-smoke, and glass-break. So fusion is a small, inspectable problem: nine numbers in, three numbers out.”

“We compare two methods. Simple averaging needs no training and is transparent — but it treats all senses as equally trustworthy. It also fails badly on glass break, because video and sensors always output zero probability for glass; averaging dilutes the only signal that can hear it. Our second method is a logistic regression over the nine probabilities, trained only on 600 validation scenarios. It learns per-class trust.”

“How do we test fusion when the three datasets were never recorded together? We build controlled scenarios from real held-out rows of the same split: one video frame, one audio clip, one sensor row, aligned to a chosen true class. We inject 10% modality dropout and 10% false triggers — both fixed in advance, never tuned on test. Train is 500 scenarios, validation 600, test 900, with test supports of 287 normal, 319 fire, and 294 glass.”

“The honest boundary is on the slide: the rows are real, but the alignment is simulated. We report single-modality baselines, pairwise ablations, and the full three-modality fusion on that same test set, with accuracy, macro-F1, per-class precision/recall, confusion matrices, false-alarm rate, fire-vs-rest ROC/PR, and a robustness curve up to 30% noise.”
""")
    add_text(slide, 0.62, 1.98, 5.8, 0.22, "TWO WAYS TO COMBINE", size=8.4, color=MUTED,
             bold=True, tracking=1.25)
    rect(slide, 0.62, 2.30, 6.05, 1.16, fill=WHITE, line=LINE, lw=0.8, radius=0.13)
    add_text(slide, 0.86, 2.44, 4.4, 0.2, "SIMPLE AVERAGE", size=8.4, color=SLATE, bold=True, tracking=1.1)
    add_text(slide, 0.86, 2.66, 5.55, 0.28, "Mean of the three probability vectors", size=11.6,
             color=INK, bold=True)
    add_text(slide, 0.86, 2.96, 5.55, 0.42,
             "No training, fully transparent. But a confident sense can drown the others — glass exists only in audio.",
             size=9.2, color=INK2, line_spacing=1.06)

    rect(slide, 0.62, 3.58, 6.05, 1.36, fill=WARM_CARD, line=WARM_LINE, lw=0.9, radius=0.13)
    add_text(slide, 0.86, 3.72, 4.1, 0.2, "LOGISTIC REGRESSION", size=8.4, color=EMBER, bold=True,
             tracking=1.1)
    pill(slide, 5.10, 3.69, 1.33, 0.25, "USED IN APP", fill=EMBER, color=WHITE, size=6.8,
         tracking=0.6)
    add_text(slide, 0.86, 3.94, 5.55, 0.3, "9 inputs → 3 class probabilities", size=13.0,
             color=INK, font=F_DISPLAY, bold=True)
    add_text(slide, 0.86, 4.28, 5.55, 0.55,
             "Trained only on 600 validation scenarios. Learns per-class trust: audio for glass, video + sensors for fire/smoke.",
             size=9.2, color=INK2, line_spacing=1.07)

    add_text(slide, 0.62, 5.12, 5.8, 0.2, "EVALUATION LADDER", size=8.4, color=MUTED, bold=True,
             tracking=1.25)
    ladder = [(0.62, 1.72, "3 single baselines"), (2.60, 1.78, "+ pairwise ablations"),
              (4.64, 2.03, "full fusion: avg vs logistic")]
    for lx, lw, txt in ladder:
        pill(slide, lx, 5.38, lw, 0.36, txt, fill=WHITE, color=INK2, border=LINE, size=8.1)
    arrow(slide, 2.34, 5.56, 2.58, 5.56, color=SLATE, lw=1.2)
    arrow(slide, 4.38, 5.56, 4.62, 5.56, color=SLATE, lw=1.2)
    add_text(slide, 0.62, 5.86, 6.05, 0.24,
             "Metrics: accuracy · macro-F1 · per-class P/R · confusion · FAR · ROC/PR · robustness",
             size=8.2, color=MUTED)

    # right dark testbed card
    rect(slide, 6.93, 2.30, 5.79, 3.84, fill=INK, radius=0.16)
    add_text(slide, 7.19, 2.46, 5.2, 0.2, "FUSION TESTBED  ·  HOW SCENARIOS ARE BUILT",
             size=8.2, color=AMBER_BRIGHT, bold=True, tracking=1.15)
    add_text(slide, 7.19, 2.68, 5.2, 0.34, "Real rows, controlled noise.", size=17.5,
             color=DARK_TEXT, font=F_DISPLAY, bold=True)
    steps = [
        ("01", "ALIGN", "One real held-out row per modality, pulled from the same split."),
        ("02", "PERTURB", "10% modality dropout and 10% false triggers — pre-registered, never tuned on test."),
        ("03", "SPLIT", "500 train / 600 validation / 900 test scenarios; test supports 287 normal, 319 fire, 294 glass."),
    ]
    for i, (num, name, desc) in enumerate(steps):
        sy = 3.20 + i * 0.66
        add_text(slide, 7.20, sy, 0.45, 0.26, num, size=11.5, color=AMBER_BRIGHT, font=F_DISPLAY, bold=True)
        add_text(slide, 7.76, sy - 0.01, 4.6, 0.22, name, size=8.8, color=DARK_TEXT, bold=True, tracking=1.0)
        add_text(slide, 7.76, sy + 0.22, 4.62, 0.4, desc, size=8.8, color=DARK_MUTED, line_spacing=1.06)

    rect(slide, 7.19, 5.24, 5.27, 0.72, fill="#1A273C", line="#344862", lw=0.8, radius=0.10)
    add_text(slide, 7.40, 5.34, 4.9, 0.2, "HONEST BOUNDARY", size=7.6, color=AMBER_BRIGHT, bold=True,
             tracking=1.15)
    add_text(slide, 7.40, 5.54, 4.88, 0.36,
             "Simulated cross-dataset scenarios, not synchronized real incidents. Rows are real; alignment is the simulation.",
             size=8.4, color=DARK_TEXT, line_spacing=1.02)
