## Project Overview
    Supreme Media Master is a multimodal media intelligence platform that ingests local recordings and selected live-stream sources, transcribes speech with timestamp alignment, indexes transcripts for semantic search, detects loud or escalated audio events, performs low-power vehicle and color review on video, flags behaviorally relevant language patterns, and organizes all outputs into structured case logs and searchable archives.
    
    ## Core Architecture
    - **Transcription:** OpenAI Whisper-base.en (Intel-optimized via OpenVINO). Features: V3 "BWC Sanitizer" (auto-conversion of police audio) and [MM:SS] timestamps.
    - **Database:** ChromaDB (Vector store) for semantic transcript search and behavioral logging.
    - **Visual Engine:** YOLOv8n (Nano) for vehicle and color detection. Throttled to 1 frame per second to prevent overheating.
    - **Behavioral Analyst:** spaCy (en_core_web_sm) + Hugging Face for detecting manipulation tactics, aggressive language, and misconduct clusters.
    
    ## Current Status & Optimization
    The system is currently optimized for "Moderate Demand" mode to ensure thermal stability on consumer hardware (Intel i5-13th Gen). Analysis runs sequentially to maintain CPU usage below 70%.
