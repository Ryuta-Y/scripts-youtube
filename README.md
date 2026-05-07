# Speaker-Aware Subtitle Research Pipeline

複数人が話す動画・音声から、話者を意識した字幕を生成して評価するための
Colab向け研究用パイプラインです。

この公開用フォルダは、現在の本筋である `03` から `05` のColabノートブックを中心に整理したものです。古い探索ノートブック、APIサービス実験用スクリプト、ローカルキャッシュ、生成済みデータ、モデル重み、実験結果、秘密情報は含めていません。

## 何ができるか

- 小規模な正解付きデータを取得・登録する。
- WhisperXで音声認識を行う。
- pyannoteで話者分離を行う。
- ASR結果と話者区間を融合して、話者付き字幕を作る。
- SpeechBrainで音声分離を試す。
- 短い動画クリップをVLMへ渡すための窓を作る。
- LLMで字幕を整形し、元の内容を壊していないかを確認する。
- 手法ごとにWER/CER、字幕品質、成果物パス、プレビュー動画、レポートを保存する。

## 主な実験手法

| ID | 内容 | 目的 |
| --- | --- | --- |
| B0 | 混合音声ASR | 元音声だけで字幕を作るベースライン。 |
| B1 | ASR + 話者分離 | 誰が話したかを付ける。 |
| B2 | B1 + 映像上の話者情報 | AVAなどのactive speaker情報がある場合に使う。 |
| B3 | B1 + 音声分離 | SpeechBrain SepFormerで分離音声を作り比較する。 |
| B4 | B1 + 登録話者TSE | 登録話者音声がある場合のtarget speaker extraction枠。 |
| B5 | B1 + VLM | 発話前後の短い動画をVLMに渡して文脈情報を見る。 |
| B6 | B1 + LLM整形 | 字幕を読みやすく整形し、内容保存チェックを行う。 |
| B7 | 統合出力 | 字幕、スクリプト、評価、プレビュー、レポートをまとめる。 |

## 使用する主なモデル

- ASR: WhisperX / Whisper `large-v3` またはGPUに応じた自動選択モデル。
- 話者分離: `pyannote/speaker-diarization-community-1`。
- 音声分離: `speechbrain/sepformer-wsj02mix`。
- VLM: `Qwen/Qwen2.5-VL-3B-Instruct`。
- LLM: `Qwen/Qwen2.5-1.5B-Instruct`。
- TSE: WeSep形式の外部コマンドフック。環境に応じてコマンドを指定する前提です。

## フォルダ構成

```text
notebooks/
  03_small_pilot_download_and_run_colab.ipynb
  04_dynamic_video_registry_colab.ipynb
  05_dynamic_b0_b7_experiments_colab.ipynb

scripts/
  run_colab_small_pilot.py
  run_colab_dynamic_video_preflight.py
  run_dynamic_video_experiments.py
  run_whisperx.py
  run_pyannote.py
  run_speechbrain_separation.py
  run_qwen_vl_video_batch.py
  run_hf_text_llm_batch.py
  create_subtitle_preview.py

src/ysub/
  CLI、データ登録、正規化、融合、評価、字幕出力、レポート生成などの実装。

tests/
  軽量なユニットテスト。
```

## Colabでの置き場所

Google Drive上では次の場所に置く想定です。

```text
/content/drive/MyDrive/research/youtube_speaker_subtitle/code/youtube_subtitle_pipeline
```

実験データや結果は、実行時に次の場所へ出力されます。

```text
/content/drive/MyDrive/research/youtube_speaker_subtitle/01_data/
/content/drive/MyDrive/research/youtube_speaker_subtitle/02_work/
/content/drive/MyDrive/research/youtube_speaker_subtitle/05_results/
/content/drive/MyDrive/research/youtube_speaker_subtitle/06_reports/
```

## 実行順

1. `notebooks/03_small_pilot_download_and_run_colab.ipynb`
   - GPU推奨。
   - AMI小規模データで、ASR、話者分離、字幕生成、評価、プレビュー作成まで確認する。

2. `notebooks/04_dynamic_video_registry_colab.ipynb`
   - CPUでよい。
   - MELD、JTubeSpeech、AVA、MiniLibriMix、ReazonSpeech、manifest指定データなどを小規模に取得または登録する。
   - 取得できない申請制データや制限付きデータがあっても、soft-failで処理を進める設計です。

3. `notebooks/05_dynamic_b0_b7_experiments_colab.ipynb`
   - GPU推奨。
   - 登録済みクリップに対してB0-B7を実行し、手法ごとの字幕・評価・レポート・プレビューを作る。

## Colab設定

- Python: Colab標準のPython 3.12系を想定。
- GPU: Notebook 03と05ではT4以上を推奨。L4以上だと安定して速いです。
- `HF_TOKEN`: Colab Secretsに登録してください。pyannote、Qwen、Hugging Faceデータセットで使います。
- `ffmpeg`: Colab環境にある前提で、音声抽出や字幕付きプレビュー動画作成に使います。

## 主な成果物

`05_results/dynamic_video_pilot/<run_name>/` 以下に出ます。

```text
status.json              実行全体の成功/失敗と不足情報
experiment_rows.csv      クリップ別・手法別の評価表
experiment_summary.json  集計結果
experiment_report.md     研究レポート
dashboard.html           グラフ付きダッシュボード
clips/<clip_id>/<B*>/    各手法の字幕、JSON、スクリプト、プレビューなど
```

AMI小規模pilotは主に次へ出ます。

```text
05_results/ami_ES2002a_*
02_work/ami_ES2002a/
```

## ローカル確認

GitHubへ載せる前に、コピーしたフォルダ内で次を実行します。

```bash
cd youtube_subtitle_pipeline
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m compileall -q src scripts
```

## 含めていないもの

- ダウンロード済み動画・音声・字幕データ。
- WhisperX、pyannote、SpeechBrain、Qwenなどのモデル重み。
- Colab Secrets、HF token、API key。
- `01_data/`, `02_work/`, `05_results/`, `06_reports/` の生成物。
- 古い探索ノートブックや、現在のB0-B7本筋で使わない外部APIサービスrunner。

このため、GitHubにはコードとノートブックだけを置き、実データと実験結果はColab上のGoogle Driveに生成する運用です。
