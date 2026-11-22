"""音声チャンクの時系列で、TTS 直後に発話開始が出ないことを通しで確かめる。"""
import unittest
from types import SimpleNamespace

from auditory_cues.audio import AudioChunker, audio_data_to_float_mono
from auditory_cues.gate import SpeechGate
from auditory_cues.speech_interval import is_speech_active

FRAME_SEC = 0.032
FRAME_SAMPLES = 512


def high_audio_chunk():
    data = SimpleNamespace(float32_data=[], int16_data=[12000] * FRAME_SAMPLES,
                           int8_data=[], uint8_data=[], int32_data=[])
    return SimpleNamespace(audio=SimpleNamespace(
        info=SimpleNamespace(format=8, channels=1, rate=16000), audio_data=data))


class TimelineTest(unittest.TestCase):
    def test_no_speech_onset_right_after_tts(self):
        chunker = AudioChunker(FRAME_SAMPLES)
        gate = SpeechGate(gate_sec=0.3)
        tts_end_sec = None
        robot_speaking_until = None
        states = []

        for index in range(80):
            now_sec = (index + 1) * FRAME_SEC
            message = high_audio_chunk()
            samples = audio_data_to_float_mono(
                message.audio.audio_data, message.audio.info.channels, message.audio.info.format)
            frames = chunker.push(samples)
            self.assertEqual(len(frames), 1)

            if index == 15:
                # TTS 開始。人の発話状態はここで捨てる。
                gate.on_tts_chunk()
                tts_end_sec = now_sec + 0.096
                robot_speaking_until = tts_end_sec

            robot_speaking = (robot_speaking_until is not None
                              and is_speech_active(now_sec, robot_speaking_until))
            active = gate.update(0.9, now_sec, robot_speaking, tts_end_sec)
            states.append((now_sec, active, gate.onset_sec))

        # TTS 開始 (0.512 s) からゲートが開く 0.908 s までは開始しない。
        for now_sec, active, onset in states:
            if 0.512 <= now_sec <= 0.908:
                self.assertFalse(active, now_sec)
                self.assertIsNone(onset, now_sec)
        # ゲートが開いて 150 ms 以上続いたら開始する。onset はゲートが開いた時刻。
        self.assertTrue(states[-1][1])
        self.assertAlmostEqual(states[-1][2], 0.908, places=6)


if __name__ == "__main__":
    unittest.main()
