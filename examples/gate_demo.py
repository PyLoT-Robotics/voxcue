"""Deterministic speech-gate demonstration; no ROS, microphone or model required."""
from auditory_cues.gate import SpeechGate


def main():
    gate = SpeechGate()
    previous = False
    events = []
    for i in range(120):
        now = (i + 1) * 0.032
        speaking = 1.28 <= now < 1.92
        tts_end = 1.92 if now >= 1.92 else None
        probability = 0.9 if now < 2.88 else 0.0
        active = gate.update(probability, now, robot_speaking=speaking,
                             robot_speech_end_sec=tts_end)
        if active != previous:
            print(f"{now:.3f}s speech_active={active} onset={gate.onset_sec}")
            events.append(active)
        previous = active
    assert events == [True, False, True, False], events


if __name__ == "__main__":
    main()
