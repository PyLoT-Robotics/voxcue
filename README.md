# VoxCue

**Speech activity cues for robots, with self-speech gating.**

[日本語](docs/README.ja.md) · [Configuration](config/auditory_cue.yaml) · [Source provenance](PROVENANCE.md)

VoxCue turns continuous microphone audio into speech probability, energy and
stable speech intervals. It suppresses speech activity while the robot's own
TTS audio is playing and for a short period afterwards. Use the cues to trigger
attention, listening or other interaction behaviors without running speech
recognition continuously.

Developed by PyLoT Robotics for RoboCup@Home. The repository is currently private;
the code is licensed under Apache-2.0. The Python/ROS package is named
`auditory_cues` to preserve existing integrations.

## What it provides

- CPU Silero VAD inference on 16 kHz audio in 512-sample (32 ms) frames.
- Separate speech-start/end thresholds and minimum durations.
- A TTS playback gate, post-playback holdoff and stale-input handling.
- ROS 2 JSON cues at a configurable rate (20 Hz by default).
- ROS-independent gate/audio helpers, a model wrapper, and automated tests.

This is a playback-aware gate, **not acoustic echo cancellation**: human speech
is also suppressed during robot playback. It does not identify/localize speakers,
transcribe speech, or decide where the robot should look. Silero supplies the VAD
model; PyLoT's contribution is the cue integration, gating and interval handling.

## Try it without ROS or a model

Python 3.10+ is the development target. From a checkout:

```bash
git clone https://github.com/PyLoT-Robotics/voxcue.git
cd voxcue
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/gate_demo.py
python -m pytest -q
```

Private clone access requires GitHub authentication. The demo feeds synthetic
probabilities into the real gate: activity starts, stops during TTS, resumes
after holdoff, and stops after silence. It downloads no weights. Tests use fake
VAD/ROS interfaces where needed; they do not certify microphone or robot behavior.

Use the gate with your own VAD and monotonic timestamps:

```python
from auditory_cues.gate import SpeechGate

gate = SpeechGate()
for i in range(8):
    active = gate.update(0.9, now_sec=(i + 1) * 0.032)
print(active, gate.onset_sec)  # True, onset near 0.0
```

Call `update` once per audio frame; use a consistent clock for frame-end and
TTS-end timestamps. For TTS, pass `robot_speaking=True` during playback and
`robot_speech_end_sec` afterwards. `on_tts_chunk()` resets any current human
speech interval immediately. The demo shows the full sequence.

## ROS 2 quick start

The original integration targets Ubuntu 22.04 / ROS 2 Humble. Full ROS/hardware
validation is separate from the Python tests. Install ROS 2 and rosdep first.
`audio_common_msgs` comes from [audio_common](https://github.com/mgonzs13/audio_common);
its messages are external dependencies, not bundled in VoxCue.

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/voxcue_ws/src
cd ~/voxcue_ws/src
git clone https://github.com/PyLoT-Robotics/voxcue.git
git clone https://github.com/mgonzs13/audio_common.git
cd ~/voxcue_ws
rosdep install --from-paths src --ignore-src -r -y
python3 -m pip install './src/voxcue[vad]'
colcon build --symlink-install --packages-up-to auditory_cues
source install/setup.bash
ros2 launch auditory_cues auditory_cue.launch.py
```

The pip VAD extra installs NumPy, ONNX Runtime and Hugging Face Hub in the Python
environment used by the node. The launch starts only VoxCue: supply your own
microphone and TTS publishers. There is no dependency on the PyLoT monorepo,
Whisper, OpenAI or gaze arbitration.

Check output in another sourced terminal:

```bash
ros2 topic echo /auditory/cue
ros2 topic hz /auditory/cue
```

For custom topics and parameters, run the executable directly:

```bash
ros2 run auditory_cues auditory_cue_node --ros-args \
  --params-file /absolute/path/to/auditory_cue.yaml \
  -r /audio/in:=/microphone/audio \
  -r /audio:=/tts/audio \
  -r /auditory/cue:=/interaction/speech
```

The supplied YAML uses `/auditory_cue_node` as its key. Keep the node name or
adjust the key if you rename/namespace the node. The launch file uses the bundled
YAML; it does not currently expose a custom-config launch argument.

## ROS interface

| Topic | Type | Direction | Purpose |
|---|---|---|---|
| `/audio/in` | `audio_common_msgs/msg/AudioStamped` | Subscribe | Microphone audio, SensorDataQoS |
| `/audio` | `audio_common_msgs/msg/AudioStamped` | Subscribe | Robot TTS audio for playback gating |
| `/auditory/cue` | `std_msgs/msg/String` | Publish | JSON cue, including when audio is absent |

The original microphone stream is float32 (`format=1`), mono, 16 kHz, 512 samples
per chunk. The audio helper converts supported PCM formats and mixes channels to
mono; arbitrary chunk lengths are buffered into 512-sample VAD frames. Other
sample rates are rejected, not resampled. Align TTS audio timestamps with actual
playback: sending an entire utterance far in advance is not a playback signal.

```json
{"stamp":123.4,"vad_prob":0.82,"energy_dbfs":-24.1,"speech_active":true,"speech_onset_sec":123.25,"robot_speaking":false}
```

| Field | Meaning |
|---|---|
| `stamp` | Cue time, seconds in the node clock |
| `vad_prob` | Latest VAD probability; zero for stale input |
| `energy_dbfs` | Audio energy in dBFS, bounded by the configured floor |
| `speech_active` | Debounced and gated speech state |
| `speech_onset_sec` | Start of the confirmed speech interval; `null` when inactive |
| `robot_speaking` | TTS playback state; excludes the post-playback holdoff |

TTS chunks with gaps up to 0.2 s are treated as continuous playback. A TTS start
clears a current human speech interval. Missing microphone input clears speech
activity after `audio_stale_sec`. These cues are not a speaker attribution result.

## Parameters

Set at startup; dynamic reconfiguration is not provided.

| Parameter | Default | Meaning |
|---|---|---|
| `model_repo` | `mgonzs13/silero-vad-onnx` | Hugging Face model repository |
| `model_filename` | `silero_vad.onnx` | Model filename |
| `model_path` | empty | Local ONNX file; skips download when supplied |
| `sample_rate` | `16000` | Required input rate, Hz |
| `start_threshold` | `0.5` | Speech-start probability |
| `end_threshold` | `0.35` | Speech-end probability |
| `min_speech_ms` | `150` | Continuous start-threshold duration |
| `min_silence_ms` | `128` | Continuous below-end-threshold duration |
| `gate_sec` | `0.3` | Holdoff after TTS ends, seconds |
| `audio_stale_sec` | `0.5` | Input timeout, seconds |
| `publish_rate_hz` | `20.0` | Cue output rate |
| `energy_floor_dbfs` | `-100.0` | Lower bound for energy output |

Require `0 <= end_threshold < start_threshold <= 1`. The included model wrapper
expects Silero v5-compatible state/context and 16 kHz / 512-sample frames.

## Models and offline use

The first real inference session downloads the default model through Hugging Face
Hub unless `model_path` is supplied. Internet access is needed for that download.
For offline use, provision a compatible ONNX file beforehand:

```bash
ros2 run auditory_cues auditory_cue_node --ros-args \
  -p model_path:=/absolute/path/to/silero_vad.onnx
```

No weights are checked in. Record the model revision/checksum for reproducible
experiments; the default download currently follows the model repository's
current revision. Consult the model's own license and provenance separately.

## Troubleshooting and validation

- No speech: check audio rate, format, timestamps and VAD model logs. Inspect
  `/audio/in` with `ros2 topic echo /audio/in --once`.
- Gate remains closed: check for unintended publishers on `/audio` and whether
  TTS timestamps match playback.
- Package not found: source `install/setup.bash`; check `ros2 pkg prefix auditory_cues`.
- Missing VAD dependencies: install the `[vad]` extra into the node's Python environment.

On a real robot, verify silence, human speech, TTS-only playback, speech after
TTS, and microphone disconnection. For comparison experiments report false
activations during TTS, missed human speech, onset latency and CPU load. No
hardware accuracy or benchmark numbers are claimed in this initial extraction.

## Development and license

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python examples/gate_demo.py
python -m compileall -q auditory_cues launch
```

If your shell already sources ROS, unrelated pytest plugins can be auto-loaded.
For the isolated core tests use
`env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`.

CI runs Python tests and the demo on Python 3.10 and 3.12. Core files are in
`auditory_cues/{gate,audio,cue,speech_interval}.py`; `silero_vad.py` adapts ONNX and
`auditory_cue_node.py` supplies ROS I/O. Contributions should include a reproducible
case and tests for changed behavior; report integration issues with ROS/Python
versions, audio format and relevant parameters.

Licensed under [Apache-2.0](LICENSE). Third-party libraries and models retain
their own licenses. See [PROVENANCE.md](PROVENANCE.md) for the extraction source.
