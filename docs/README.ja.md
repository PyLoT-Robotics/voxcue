# VoxCue

**ロボット自身の発話をゲートする、常時発話検出ライブラリ。**

[English / 完全なAPI・パラメータ一覧](../README.md)

マイク入力から発話確率・音量・安定した発話区間を生成します。
ロボットのTTS再生中と終了直後は発話検出を抑えます。
音声認識の待機中以外にも、対話開始や注意の切り替えに利用できます。
リポジトリ名はVoxCue、Python / ROS 2パッケージ名は互換性のため
`auditory_cues` を維持しています。現在はprivate、ライセンスはApache-2.0です。

## ROSなしで試す

Python 3.10以上を開発対象としています。

```bash
git clone https://github.com/PyLoT-Robotics/voxcue.git
cd voxcue
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/gate_demo.py
python -m pytest -q
```

privateリポジトリへのアクセスにはGitHub認証が必要です。
デモは合成したVAD確率で実際のゲートを駆動します。マイク・ROS・モデル取得は不要です。
人の発話開始 → TTS開始で停止 → TTS終了後の待機を経て再開 → 無音で停止、を確認します。

## ROS 2で使う

元の統合環境はUbuntu 22.04 / ROS 2 Humbleです。
ROS 2とrosdepを導入した環境で実行してください。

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

起動するのはVoxCueのみです。マイク入力とTTS出力は別途用意します。
`audio_common_msgs` は外部依存で、PyLoTのmonorepoは不要です。

| トピック | 役割 |
|---|---|
| `/audio/in` | マイクの `audio_common_msgs/msg/AudioStamped` |
| `/audio` | ロボット自身のTTSの同型音声メッセージ |
| `/auditory/cue` | `std_msgs/msg/String` のJSON、既定20 Hz |

元の入力はfloat32（format=1）、mono、16 kHz、512サンプルです。
16 kHz以外はリサンプルせず破棄します。TTSは実際の再生時刻に合わせてください。

```bash
ros2 topic echo /auditory/cue
ros2 run auditory_cues auditory_cue_node --ros-args \
  --params-file /absolute/path/to/auditory_cue.yaml \
  -r /audio/in:=/microphone/audio -r /audio:=/tts/audio
```

設定ファイルは [auditory_cue.yaml](../config/auditory_cue.yaml)。
付属launchは同梱設定を使うため、独自設定は上記の直接起動で指定します。
パラメータは起動時に読み、動的変更には対応していません。

## 出力の読み方

- `vad_prob`: 最新のVAD確率。
- `energy_dbfs`: 音声のエネルギー。
- `speech_active`: ヒステリシスとTTSゲートを適用した発話状態。
- `speech_onset_sec`: 発話中の開始時刻。非発話時はnull。
- `robot_speaking`: TTS再生状態。終了後のゲート期間は含みません。
- `stamp`: ノードの時計による秒単位の時刻。

既定では開始確率0.5が150 ms、終了確率0.35未満が128 ms続いたら状態を変更します。
TTS終了後0.3秒はゲートし、マイク入力が0.5秒途切れると発話状態を解除します。

## モデル・制約

初回の実推論ではHugging FaceからSilero ONNXを取得します。
オフラインでは `-p model_path:=/absolute/path/to/silero_vad.onnx` を指定します。
モデル重みは同梱していません。実験ではモデルのrevision/checksumを記録してください。

これは音響エコーキャンセルではなく再生状態によるゲートです。
ロボットが話している間は、人の割り込み発話も抑えます。
話者の識別・方向推定・文字起こし・視線制御は行いません。
Sileroモデル自体は外部成果であり、PyLoTの貢献はゲート・区間管理・ROS統合です。

実機では、人の声・無音・TTSのみ・TTS終了後の声・マイク断線を確認してください。
Pythonテストは偽VAD / ROSを含み、実マイクやONNXモデルを使う試験とは別です。
初回切り出し時点では実機精度やCPU負荷の数値を主張していません。

## 開発・ライセンス

CIはPython 3.10 / 3.12でテストとデモを実行します。
不具合報告にはROS/Pythonバージョン、音声形式、設定、再現手順を添えてください。

[Apache-2.0](../LICENSE)。外部ライブラリ・モデルにはそれぞれのライセンスが適用されます。
切り出し元のコミットと変更点は [PROVENANCE.md](../PROVENANCE.md) に記録しています。
