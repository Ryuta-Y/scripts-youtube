import csv
import io
import ast
import importlib.util
import math
import sys
import tarfile
import tempfile
import types
import unittest
import wave
import zipfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ysub.active_speaker import (
    attach_active_speaker_evidence,
    evaluate_active_speaker_segments,
    normalize_active_speaker_data,
)
from ysub.asr_eval import evaluate_asr_texts, normalize_asr_eval_text
from ysub.adapters.asr import normalize_whisperx_json
from ysub.adapters.diarization import load_pyannote_pipeline, normalize_rttm, write_pyannote_outputs
from ysub.adapters.service import normalize_assemblyai_response, normalize_deepgram_response
from ysub.audio import wav_info
from ysub.calibration import VerificationTrial, calibrate_thresholds
from ysub.cli import main
from ysub.config import validate_config
from ysub.data_registry import (
    add_asset_record,
    asset_manifest_to_markdown,
    empty_asset_manifest,
    register_asset,
    summarize_asset_manifest,
)
from ysub.dataset_inventory import (
    default_dataset_records,
    inventory_to_markdown,
    load_inventory,
    write_default_inventory,
)
from ysub.dynamic_clip_registry import (
    DynamicClipRecord,
    add_clip_record,
    clip_registry_to_markdown,
    empty_clip_registry,
    summarize_clip_registry,
)
from ysub.dynamic_experiments import (
    default_experiment_specs,
    new_experiment_row,
    summarize_experiment_rows,
    write_research_report_bundle,
)
from ysub.dynamic_video_download import (
    build_jtubespeech_ytdlp_command,
    build_meld_clip_plans,
    download_ava_active_speaker_video_pilot,
    download_jtubespeech_csv_subset,
    download_meld_video_pilot,
    download_racing_game_commentary_pilot,
    download_laborotvspeech_access_plan,
    extract_minilibrimix_subset,
    extract_selected_meld_videos,
    read_ava_label_video_ids,
    parse_meld_timestamp,
    read_ava_file_names,
    select_meld_clip_rows,
)
from ysub.exceptions import SchemaError
from ysub.experiment_table import (
    collect_rows_from_spec,
    summarize_win_conditions,
    write_experiment_csv,
)
from ysub.fusion import fuse_words_and_turns, speaker_candidates_for_word
from ysub.io import read_json, write_json
from ysub.llm_refinement import assess_content_preservation, refine_utterances_dry_run
from ysub.manifest import build_manifest, save_manifest, validate_manifest
from ysub.metrics import cer, levenshtein_distance, wer
from ysub.media_preview import build_subtitle_preview_command, ffmpeg_filter_quote
from ysub.overlap_eval import OverlapCase, aggregate_overlap_metrics, evaluate_overlap_case
from ysub.pilot_plan import build_pilot_plan
from ysub.pipeline import (
    create_demo_words_turns,
    create_run_context,
    evaluate_text_pair,
    run_adjudication,
    run_baseline_fusion,
    write_run_report,
)
from ysub.paths import ProjectLayout, make_run_id
from ysub.quality_gate import default_quality_gate_spec, evaluate_quality_gate_spec
from ysub.reference_subtitles import parse_srt_or_vtt, parse_subtitle_timestamp, write_reference_subtitle_import
from ysub.result_pack import ArtifactEntry, write_result_pack
from ysub.schemas import Candidate, SpeakerTurn, Utterance, WordToken
from ysub.speaker_verification import cosine_similarity, verify_embedding_files, verify_embeddings
from ysub.small_data_download import (
    ami_audio_url,
    ava_active_speaker_csv_to_segments,
    derive_ami_reference,
    parse_ami_words_xml,
)
from ysub.subtitles import srt_timestamp, utterances_to_script_markdown, utterances_to_srt
from ysub.subtitle_postprocess import postprocess_subtitle_utterances, subtitle_cps
from ysub.subtitle_quality import (
    Interval,
    evaluate_highlight_intervals,
    evaluate_subtitle_quality,
    subtitle_quality_to_markdown,
)
from ysub.synthetic import MixSource, mix_wavs
from ysub.vlm_windows import build_vlm_window_command, compute_vlm_window_times, plan_vlm_windows


class SchemaTests(unittest.TestCase):
    def test_word_token_accepts_text_alias(self):
        word = WordToken.from_dict({"text": "hello", "start": 0.1, "end": 0.4, "confidence": 0.9})
        self.assertEqual(word.word, "hello")
        self.assertEqual(word.asr_confidence, 0.9)

    def test_word_token_rejects_negative_time(self):
        with self.assertRaises(SchemaError):
            WordToken.from_dict({"word": "bad", "start": -0.1, "end": 0.2})

    def test_speaker_turn_accepts_speaker_alias(self):
        turn = SpeakerTurn.from_dict({"speaker": "spk1", "start": 1.0, "end": 2.0})
        self.assertEqual(turn.speaker_id, "spk1")
        self.assertEqual(turn.start, 1.0)


class FusionTests(unittest.TestCase):
    def test_speaker_candidates_by_overlap(self):
        word = WordToken(word="hello", start=0.5, end=1.0)
        turns = [
            SpeakerTurn(speaker_id="A", start=0.0, end=0.75, confidence=1.0),
            SpeakerTurn(speaker_id="B", start=0.75, end=1.2, confidence=1.0),
        ]
        candidates = speaker_candidates_for_word(word, turns)
        self.assertEqual([candidate.speaker_id for candidate in candidates], ["A", "B"])
        self.assertEqual(candidates[0].score, candidates[1].score)

    def test_fuse_words_splits_on_speaker_change(self):
        words = [
            WordToken(word="hello", start=0.0, end=0.3),
            WordToken(word="there", start=0.4, end=0.8),
            WordToken(word="yes", start=1.0, end=1.2),
        ]
        turns = [
            SpeakerTurn(speaker_id="A", start=0.0, end=0.9),
            SpeakerTurn(speaker_id="B", start=0.95, end=1.5),
        ]
        utterances = fuse_words_and_turns(words, turns, video_id="v")
        self.assertEqual(len(utterances), 2)
        self.assertEqual(utterances[0].speaker_id, "A")
        self.assertEqual(utterances[1].speaker_id, "B")
        self.assertEqual(utterances[0].raw_text, "hello there")


class MetricTests(unittest.TestCase):
    def test_levenshtein_distance(self):
        self.assertEqual(levenshtein_distance(["a", "b"], ["a", "c", "b"]), 1)

    def test_wer(self):
        self.assertEqual(wer("hello world", "hello there"), 0.5)

    def test_cer_ignores_spaces(self):
        self.assertEqual(cer("ab c", "abc"), 0.0)

    def test_asr_eval_normalization_and_metrics(self):
        self.assertEqual(normalize_asr_eval_text("Hello, WORLD!"), "hello world")
        result = evaluate_asr_texts("hello world", "hello there")
        self.assertEqual(result["reference_word_count"], 2)
        self.assertEqual(result["wer"], 0.5)


class ManifestPathTests(unittest.TestCase):
    def test_project_layout_and_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            layout = ProjectLayout.from_root(root)
            layout.create()
            self.assertTrue(layout.data_raw.exists())
            run_id = make_run_id("test")
            run_dir = layout.create_run(run_id, {"x": 1})
            self.assertTrue((run_dir / "run_manifest.json").exists())

    def test_manifest_build_save_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "video.mp4"
            video.write_bytes(b"fake")
            manifest = build_manifest(videos=[video], language="ja")
            self.assertTrue(manifest["videos"][0]["sha256"])
            out = tmp_path / "manifest.json"
            save_manifest(out, manifest)
            loaded = read_json(out)
            validate_manifest(loaded)


def write_tone(path: Path, freq: float, duration: float = 0.1, sample_rate: int = 8000):
    frames = int(duration * sample_rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        data = bytearray()
        for i in range(frames):
            sample = int(12000 * math.sin(2 * math.pi * freq * i / sample_rate))
            data += sample.to_bytes(2, byteorder="little", signed=True)
        wav.writeframes(bytes(data))


@contextmanager
def fake_pyannote_module(pipeline_cls):
    old_pyannote = sys.modules.get("pyannote")
    old_audio = sys.modules.get("pyannote.audio")
    pyannote = types.ModuleType("pyannote")
    audio = types.ModuleType("pyannote.audio")
    audio.Pipeline = pipeline_cls
    pyannote.audio = audio
    sys.modules["pyannote"] = pyannote
    sys.modules["pyannote.audio"] = audio
    try:
        yield
    finally:
        if old_pyannote is None:
            sys.modules.pop("pyannote", None)
        else:
            sys.modules["pyannote"] = old_pyannote
        if old_audio is None:
            sys.modules.pop("pyannote.audio", None)
        else:
            sys.modules["pyannote.audio"] = old_audio


class SyntheticTests(unittest.TestCase):
    def test_mix_wavs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a = tmp_path / "a.wav"
            b = tmp_path / "b.wav"
            out = tmp_path / "mix.wav"
            manifest = tmp_path / "mix_manifest.json"
            write_tone(a, 440)
            write_tone(b, 660)
            mix_wavs([MixSource(str(a), 1.0), MixSource(str(b), 0.5)], out, manifest_path=manifest)
            info = wav_info(out)
            self.assertEqual(info["sample_rate"], 8000)
            self.assertEqual(info["channels"], 1)
            self.assertTrue(manifest.exists())


class NormalizerTests(unittest.TestCase):
    def test_normalize_whisperx_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "whisperx.json"
            out = tmp_path / "words.json"
            write_json(src, {"segments": [{"words": [{"word": "hi", "start": 0.0, "end": 0.2, "score": 0.8}]}]})
            words = normalize_whisperx_json(src, out)
            self.assertEqual(words[0].word, "hi")
            self.assertEqual(read_json(out)[0]["word"], "hi")

    def test_normalize_rttm(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "x.rttm"
            out = tmp_path / "turns.json"
            src.write_text("SPEAKER file1 1 0.00 1.25 <NA> <NA> spk1 <NA> <NA>\n", encoding="utf-8")
            turns = normalize_rttm(src, out)
            self.assertEqual(turns[0].speaker_id, "spk1")
            self.assertEqual(read_json(out)[0]["end"], 1.25)

    def test_load_pyannote_pipeline_prefers_token_keyword(self):
        class FakePipeline:
            calls = []

            @classmethod
            def from_pretrained(cls, model_name, token=None):
                cls.calls.append((model_name, token))
                return {"model": model_name, "token": token}

        with fake_pyannote_module(FakePipeline):
            pipeline = load_pyannote_pipeline("model-name", "secret")

        self.assertEqual(pipeline["token"], "secret")
        self.assertEqual(FakePipeline.calls, [("model-name", "secret")])

    def test_load_pyannote_pipeline_falls_back_to_use_auth_token(self):
        class LegacyFakePipeline:
            calls = []

            @classmethod
            def from_pretrained(cls, model_name, use_auth_token=None):
                cls.calls.append((model_name, use_auth_token))
                return {"model": model_name, "token": use_auth_token}

        with fake_pyannote_module(LegacyFakePipeline):
            pipeline = load_pyannote_pipeline("legacy-model", "legacy-secret")

        self.assertEqual(pipeline["token"], "legacy-secret")
        self.assertEqual(LegacyFakePipeline.calls, [("legacy-model", "legacy-secret")])

    def test_write_pyannote_outputs_accepts_community_output(self):
        class Segment:
            def __init__(self, start, end):
                self.start = start
                self.end = end

        class DiarizeOutput:
            speaker_diarization = [
                (Segment(0.0, 0.5), "speaker A"),
                (Segment(0.5, 1.2), "speaker B"),
            ]
            exclusive_speaker_diarization = [
                (Segment(0.1, 0.4), "speaker A"),
            ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rttm = tmp_path / "out.rttm"
            out = tmp_path / "turns.json"
            turns = write_pyannote_outputs(
                DiarizeOutput(),
                rttm_path=rttm,
                json_path=out,
                source="pyannote-test",
                file_id="audio",
            )

            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0].speaker_id, "speaker_A")
            self.assertIn("SPEAKER audio 1 0.100 0.300", rttm.read_text(encoding="utf-8"))
            self.assertEqual(read_json(out)[0]["speaker_id"], "speaker_A")

    def test_normalize_assemblyai_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "assembly.json"
            out = tmp_path / "norm.json"
            write_json(src, {"utterances": [{"start": 1000, "end": 2000, "speaker": "A", "text": "hello", "confidence": 0.9}]})
            utterances = normalize_assemblyai_response(src, out)
            self.assertEqual(utterances[0]["start"], 1.0)
            self.assertEqual(utterances[0]["speaker_id"], "speaker_A")

    def test_normalize_deepgram_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "deepgram.json"
            out = tmp_path / "words.json"
            write_json(
                src,
                {
                    "results": {
                        "channels": [
                            {
                                "alternatives": [
                                    {
                                        "words": [
                                            {
                                                "word": "yo",
                                                "start": 0.0,
                                                "end": 0.2,
                                                "confidence": 0.7,
                                                "speaker": 1,
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                },
            )
            words = normalize_deepgram_response(src, out)
            self.assertEqual(words[0].speaker_candidates[0].speaker_id, "speaker_1")


class CliTests(unittest.TestCase):
    def test_cli_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            self.assertEqual(main(["init", "--root", str(root)]), 0)
            self.assertTrue((root / "03_runs").exists())

    def test_cli_wer(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["wer", "--ref", "hello world", "--hyp", "hello there"]), 0)
        self.assertIn("wer", out.getvalue())

    def test_cli_register_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            asset = tmp_path / "clip.wav"
            asset.write_bytes(b"audio")
            manifest = tmp_path / "assets.json"
            self.assertEqual(
                main(
                    [
                        "register-asset",
                        "--manifest",
                        str(manifest),
                        "--dataset-id",
                        "pilot",
                        "--path",
                        str(asset),
                        "--asset-type",
                        "audio",
                        "--role",
                        "enrollment_audio",
                        "--speaker-id",
                        "speaker_A",
                    ]
                ),
                0,
            )
            self.assertTrue(manifest.exists())

    def test_cli_dynamic_clip_and_vlm_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srt = tmp_path / "clip.srt"
            refs = tmp_path / "refs.json"
            registry = tmp_path / "dynamic_registry.json"
            plan = tmp_path / "windows" / "plan.json"
            results = tmp_path / "windows" / "results.json"
            video = tmp_path / "clip.mp4"
            audio = tmp_path / "clip.wav"
            video.write_bytes(b"fake video")
            audio.write_bytes(b"fake audio")
            srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nSpeakerA: hello\n", encoding="utf-8")
            self.assertEqual(
                main(["import-reference-subtitles", "--input", str(srt), "--out", str(refs), "--video-id", "clip"]),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "register-dynamic-clip",
                        "--registry",
                        str(registry),
                        "--clip-id",
                        "clip",
                        "--dataset-id",
                        "custom",
                        "--video-path",
                        str(video),
                        "--audio-path",
                        str(audio),
                        "--reference-utterances",
                        str(refs),
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "cut-vlm-windows",
                        "--video",
                        str(video),
                        "--utterances",
                        str(refs),
                        "--out-dir",
                        str(tmp_path / "windows"),
                        "--clip-id",
                        "clip",
                        "--plan-out",
                        str(plan),
                        "--results-out",
                        str(results),
                        "--dry-run",
                    ]
                ),
                0,
            )
            self.assertTrue(registry.exists())
            self.assertTrue(plan.exists())
            self.assertEqual(read_json(results)["window_count"], 1)

    def test_cli_dynamic_download_soft_fail_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            summary = tmp_path / "summary.json"
            self.assertEqual(
                main(
                    [
                        "download-dynamic-video-pilot",
                        "--dataset",
                        "meld",
                        "--out-dir",
                        str(tmp_path / "dynamic"),
                        "--registry",
                        str(tmp_path / "registry.json"),
                        "--annotation-url",
                        "file:///definitely/missing/meld.csv",
                        "--summary-out",
                        str(summary),
                        "--soft-fail",
                    ]
                ),
                0,
            )
            data = read_json(summary)
            self.assertFalse(data["success"])
            self.assertEqual(data["dataset"], "meld")


class ConfigPipelineTests(unittest.TestCase):
    def test_validate_config_rejects_service_ground_truth(self):
        with self.assertRaises(Exception):
            validate_config(
                {
                    "schema_version": "1.0",
                    "policy": {"service_outputs_are_ground_truth": True},
                }
            )

    def test_run_context_fusion_adjudication_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "video.wav"
            write_tone(video, 440)
            manifest = build_manifest(videos=[video], language="ja")
            manifest_path = tmp_path / "manifest.json"
            save_manifest(manifest_path, manifest)
            config_path = tmp_path / "config.json"
            write_json(
                config_path,
                {
                    "schema_version": "1.0",
                    "language": "ja",
                    "run_label": "test",
                    "policy": {
                        "service_outputs_are_ground_truth": False,
                        "llm_may_add_unheard_content": False,
                    },
                },
            )
            ctx = create_run_context(
                project_root=tmp_path / "project",
                config_path=config_path,
                manifest_path=manifest_path,
                run_id="20260101T000000Z_test",
            )
            demo = create_demo_words_turns(ctx.run_dir / "demo")
            fused = run_baseline_fusion(ctx, words_path=demo["words"], turns_path=demo["turns"], video_id="demo")
            self.assertTrue(Path(fused).exists())
            candidate_a = Candidate(
                candidate_id="a",
                candidate_type="asr",
                source="local",
                model_name="x",
                payload_path="a.json",
                score=0.9,
            )
            candidate_b = Candidate(
                candidate_id="b",
                candidate_type="service",
                source="svc",
                model_name="y",
                payload_path="b.json",
                score=0.5,
            )
            cand_path = ctx.run_dir / "candidates" / "cands.json"
            write_json(cand_path, [candidate_a.to_dict(), candidate_b.to_dict()])
            decision_path = run_adjudication(ctx, candidate_paths=[cand_path], item_id="utt1")
            self.assertEqual(read_json(decision_path)["selected_candidate"], "a")
            metrics_path = evaluate_text_pair(ctx, ref_text="hello world", hyp_text="hello there")
            self.assertIn("wer", read_json(metrics_path))
            report = write_run_report(ctx)
            self.assertTrue(Path(report).exists())


class SubtitleTests(unittest.TestCase):
    def test_srt_timestamp_and_export(self):
        self.assertEqual(srt_timestamp(1.234), "00:00:01,234")
        text = utterances_to_srt(
            [
                Utterance(
                    utt_id="u1",
                    start=0.0,
                    end=1.2,
                    raw_text="hello world",
                    speaker_id="speaker_A",
                )
            ]
        )
        self.assertIn("speaker_A: hello world", text)

    def test_script_markdown_export(self):
        text = utterances_to_script_markdown(
            [
                Utterance(
                    utt_id="u1",
                    start=1.0,
                    end=2.5,
                    raw_text="hello | world",
                    speaker_id="speaker_A",
                )
            ],
            title="Pilot Script",
        )
        self.assertIn("# Pilot Script", text)
        self.assertIn("00:00:01.000", text)
        self.assertIn("speaker_A", text)
        self.assertIn("hello \\| world", text)

    def test_build_audio_subtitle_preview_command(self):
        command = build_subtitle_preview_command(
            audio_path="audio.wav",
            subtitle_path="subtitles.srt",
            out_video_path="preview.mp4",
            max_duration_seconds=30.0,
        )
        self.assertEqual(command[0], "ffmpeg")
        self.assertIn("color=c=0x101820:s=1280x720:r=30", command)
        self.assertIn("preview.mp4", command)
        self.assertIn("-t", command)
        self.assertIn("30.0", command)
        self.assertTrue(any("subtitles='subtitles.srt'" in item for item in command))

    def test_ffmpeg_filter_quote_escapes_colon_and_quote(self):
        self.assertEqual(ffmpeg_filter_quote("a:b's.srt"), "'a\\:b\\'s.srt'")


class ReferenceSubtitleImportTests(unittest.TestCase):
    def test_parse_timestamp_and_srt_with_speaker_prefix(self):
        self.assertEqual(parse_subtitle_timestamp("00:01:02,500"), 62.5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srt = tmp_path / "clip.srt"
            srt.write_text(
                "1\n"
                "00:00:01,000 --> 00:00:02,500\n"
                "Alice: hello there\n\n"
                "2\n"
                "00:00:03,000 --> 00:00:04,000\n"
                "general kenobi\n",
                encoding="utf-8",
            )
            utterances = parse_srt_or_vtt(srt, video_id="clip1")
            self.assertEqual(len(utterances), 2)
            self.assertEqual(utterances[0].speaker_id, "Alice")
            self.assertEqual(utterances[0].raw_text, "hello there")
            self.assertEqual(utterances[1].utt_id, "clip1_ref_00002")

    def test_write_reference_subtitle_import_outputs_json_markdown_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vtt = tmp_path / "clip.vtt"
            out = tmp_path / "reference.json"
            md = tmp_path / "reference.md"
            txt = tmp_path / "reference.txt"
            vtt.write_text(
                "WEBVTT\n\n"
                "00:00:00.000 --> 00:00:01.000\n"
                "<v Bob>hi from vtt</v>\n",
                encoding="utf-8",
            )
            utterances = write_reference_subtitle_import(vtt, out, video_id="clip_vtt", markdown_path=md, text_path=txt)
            self.assertEqual(len(utterances), 1)
            self.assertEqual(utterances[0].speaker_id, "Bob")
            self.assertTrue(out.exists())
            self.assertIn("hi from vtt", txt.read_text(encoding="utf-8"))
            self.assertIn("Reference Subtitle Script", md.read_text(encoding="utf-8"))

    def test_japanese_speaker_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srt = tmp_path / "ja.srt"
            srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n山田：こんにちは\n", encoding="utf-8")
            utterances = parse_srt_or_vtt(srt, video_id="ja_clip")
            self.assertEqual(utterances[0].speaker_id, "山田")
            self.assertEqual(utterances[0].raw_text, "こんにちは")


class DynamicClipRegistryTests(unittest.TestCase):
    def test_register_and_summarize_dynamic_clip(self):
        registry = empty_clip_registry(project_id="pilot")
        add_clip_record(
            registry,
            DynamicClipRecord(
                clip_id="clip_001",
                dataset_id="meld",
                language="en",
                video_path="video.mp4",
                audio_path="audio.wav",
                reference_utterances_path="ref.json",
                speaker_labels_path="speakers.json",
                domain="dialogue",
            ),
        )
        summary = summarize_clip_registry(registry)
        self.assertEqual(summary["clip_count"], 1)
        self.assertEqual(summary["readiness"]["has_reference"], 1)
        self.assertIn("clip_001", clip_registry_to_markdown(registry))


class DynamicExperimentReportTests(unittest.TestCase):
    def test_default_b0_b7_specs_and_report_bundle(self):
        specs = default_experiment_specs()
        self.assertEqual([spec.experiment_id for spec in specs], ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7"])
        rows = [
            new_experiment_row(
                run_name="run",
                clip_id="clip_a",
                dataset_id="jtubespeech",
                language="ja",
                domain="youtube",
                experiment_id="B0",
                status="completed",
                metrics={
                    "asr": {"wer": 0.2, "cer": 0.1},
                    "subtitle_quality": {"summary": {"violation_rate": 0.3}},
                },
                artifacts={"srt": "clip_a.srt"},
            ),
            new_experiment_row(
                run_name="run",
                clip_id="clip_a",
                dataset_id="jtubespeech",
                experiment_id="B5",
                status="ready",
                metrics={"window_count": 2},
            ),
        ]
        summary = summarize_experiment_rows(rows)
        self.assertEqual(summary["row_count"], 2)
        self.assertAlmostEqual(summary["mean_wer"], 0.2)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = write_research_report_bundle(rows, Path(tmp))
            self.assertTrue(Path(artifacts["rows_json"]).exists())
            dashboard = Path(artifacts["dashboard_html"]).read_text(encoding="utf-8")
            self.assertIn("charts/status_counts.svg", dashboard)


class DynamicVideoDownloadTests(unittest.TestCase):
    def test_meld_selection_and_selected_tar_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = [
                {
                    "Sr No.": "1",
                    "Utterance": "Hi there.",
                    "Speaker": "Rachel",
                    "Emotion": "neutral",
                    "Sentiment": "neutral",
                    "Dialogue_ID": "0",
                    "Utterance_ID": "0",
                    "Season": "1",
                    "Episode": "1",
                    "StartTime": "00:00:01,000",
                    "EndTime": "00:00:02,250",
                },
                {
                    "Sr No.": "2",
                    "Utterance": "Hello.",
                    "Speaker": "Ross",
                    "Emotion": "joy",
                    "Sentiment": "positive",
                    "Dialogue_ID": "0",
                    "Utterance_ID": "1",
                    "Season": "1",
                    "Episode": "1",
                    "StartTime": "00:00:02,250",
                    "EndTime": "00:00:03,000",
                },
            ]
            selected = select_meld_clip_rows(rows, max_dialogues=1, max_clips=2, min_speakers=2)
            plans = build_meld_clip_plans(selected, split="dev")
            self.assertEqual(parse_meld_timestamp("00:00:02,250"), 2.25)
            self.assertEqual(plans[0].duration, 1.25)

            archive = tmp_path / "meld.tar.gz"
            src_video = tmp_path / "dia0_utt0.mp4"
            src_video.write_bytes(b"mp4")
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(src_video, arcname="dev_splits_complete/dia0_utt0.mp4")
            extracted = extract_selected_meld_videos(archive, [plans[0]], tmp_path / "out")
            self.assertTrue(Path(extracted[plans[0].clip_id]).exists())

    def test_download_meld_video_pilot_with_file_urls_registers_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "dev_sent_emo.csv"
            csv_path.write_text(
                "Sr No.,Utterance,Speaker,Emotion,Sentiment,Dialogue_ID,Utterance_ID,Season,Episode,StartTime,EndTime\n"
                "1,Hi there.,Rachel,neutral,neutral,0,0,1,1,\"00:00:01,000\",\"00:00:02,000\"\n"
                "2,Hello.,Ross,joy,positive,0,1,1,1,\"00:00:02,000\",\"00:00:03,000\"\n",
                encoding="utf-8",
            )
            archive = tmp_path / "MELD.Raw.tar.gz"
            for name in ["dia0_utt0.mp4", "dia0_utt1.mp4"]:
                video = tmp_path / name
                video.write_bytes(b"mp4")
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(tmp_path / "dia0_utt0.mp4", arcname="dev_splits_complete/dia0_utt0.mp4")
                tar.add(tmp_path / "dia0_utt1.mp4", arcname="dev_splits_complete/dia0_utt1.mp4")

            registry = tmp_path / "registry.json"
            summary = download_meld_video_pilot(
                out_dir=tmp_path / "dynamic",
                registry_path=registry,
                split="dev",
                max_clips=2,
                download_videos=True,
                annotation_url=f"file://{csv_path}",
                raw_archive_url=f"file://{archive}",
                max_bytes=10_000_000,
                markdown_out=tmp_path / "registry.md",
            )
            self.assertEqual(summary["extracted_video_count"], 2)
            registry_data = read_json(registry)
            self.assertEqual(len(registry_data["clips"]), 2)
            self.assertTrue(Path(registry_data["clips"][0]["reference_utterances_path"]).exists())

    def test_jtubespeech_ytdlp_command_uses_video_id(self):
        command = build_jtubespeech_ytdlp_command(video_id="abc123", out_dir="/tmp/raw", language="ja")
        self.assertIn("yt_dlp", command)
        self.assertIn("https://www.youtube.com/watch?v=abc123", command)

    def test_jtubespeech_subset_from_file_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "jtube.csv"
            out = tmp_path / "subset.csv"
            src.write_text(
                "videoid,auto,sub,channelid\n"
                "skip1,False,False,ch0\n"
                "keep1,True,False,ch1\n"
                "keep2,False,True,ch2\n",
                encoding="utf-8",
            )
            result = download_jtubespeech_csv_subset(
                f"file://{src}",
                out,
                max_clips=1,
                include_auto_subs=False,
            )
            with out.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(result.metadata["selected_rows"], 1)
            self.assertEqual(rows[0]["videoid"], "keep2")

    def test_ava_file_name_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.txt"
            path.write_text("one.mp4\n\ntwo.mp4\nthree.mp4\n", encoding="utf-8")
            self.assertEqual(read_ava_file_names(path, max_clips=2), ["one.mp4", "two.mp4"])

    def test_ava_label_video_id_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "ava.tar.bz2"
            label = Path(tmp) / "abc-activespeaker.csv"
            label.write_text("video_id,timestamp\n", encoding="utf-8")
            with tarfile.open(archive, "w:bz2") as tar:
                tar.add(label, arcname="ava_activespeaker_test_v1.0/abc-activespeaker.csv")
            self.assertEqual(read_ava_label_video_ids(archive, max_clips=1), ["abc"])

    def test_ava_downloader_keeps_successful_partial_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            registry = tmp_path / "registry.json"
            write_json(registry, empty_clip_registry(project_id="ava_test"))

            def fake_download(url, out_path, **_kwargs):
                out = Path(out_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                if out.name == "ava_speech_file_names_v1.txt":
                    out.write_text("ok.mkv\nmissing.mkv\n", encoding="utf-8")
                elif out.name == "ava_activespeaker_val_v1.0.tar.bz2":
                    label_ok = tmp_path / "ok-activespeaker.csv"
                    label_missing = tmp_path / "missing-activespeaker.csv"
                    label_ok.write_text("video_id,timestamp\nok,0.00\n", encoding="utf-8")
                    label_missing.write_text("video_id,timestamp\nmissing,0.00\n", encoding="utf-8")
                    with tarfile.open(out, "w:bz2") as tar:
                        tar.add(label_ok, arcname="ava_activespeaker_test_v1.0/ok-activespeaker.csv")
                        tar.add(label_missing, arcname="ava_activespeaker_test_v1.0/missing-activespeaker.csv")
                elif out.name == "ok.mkv":
                    out.write_bytes(b"video")
                elif out.name == "missing.mkv":
                    raise RuntimeError("404")
                return SimpleNamespace(path=str(out), to_dict=lambda: {"path": str(out), "skipped": False})

            with mock.patch("ysub.dynamic_video_download.download_file", side_effect=fake_download):
                summary = download_ava_active_speaker_video_pilot(
                    out_dir=tmp_path,
                    registry_path=registry,
                    max_clips=2,
                    download_videos=True,
                )

            self.assertEqual(summary["registered_clip_count"], 1)
            self.assertEqual(len(summary["failed_video_downloads"]), 1)
            self.assertEqual(summary["failed_video_downloads"][0]["video_id"], "missing")
            registry_data = read_json(registry)
            self.assertEqual(len(registry_data["clips"]), 1)
            self.assertTrue(Path(registry_data["clips"][0]["video_path"]).exists())

    def test_minilibrimix_subset_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive = tmp_path / "MiniLibriMix.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("MiniLibriMix/test/mix_clean/0001.wav", b"mix")
                zf.writestr("MiniLibriMix/test/s1/0001.wav", b"s1")
                zf.writestr("MiniLibriMix/test/s2/0001.wav", b"s2")
                zf.writestr("MiniLibriMix/test/mix_clean/0002.wav", b"mix2")
            extracted = extract_minilibrimix_subset(archive, tmp_path / "out", max_mixtures=1)
            self.assertEqual(len(extracted), 1)
            self.assertTrue(Path(extracted[0]["mixture_path"]).exists())
            self.assertTrue(Path(extracted[0]["source_dir"], "s1.wav").exists())

    def test_manifest_based_racing_and_laboro_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "clip.mp4"
            audio = tmp_path / "clip.wav"
            srt = tmp_path / "clip.srt"
            video.write_bytes(b"video")
            audio.write_bytes(b"audio")
            srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nAnnouncer: go\n", encoding="utf-8")
            racing_manifest = tmp_path / "racing.csv"
            racing_manifest.write_text(
                "clip_id,video_url,audio_url,srt_url,language\n"
                f"race_001,file://{video},file://{audio},file://{srt},en\n",
                encoding="utf-8",
            )
            racing_registry = tmp_path / "racing_registry.json"
            racing_summary = download_racing_game_commentary_pilot(
                out_dir=tmp_path / "racing",
                registry_path=racing_registry,
                url_manifest_path=racing_manifest,
                max_clips=1,
            )
            self.assertEqual(racing_summary["registered_clip_count"], 1)
            self.assertTrue(Path(read_json(racing_registry)["clips"][0]["reference_utterances_path"]).exists())

            laboro_manifest = tmp_path / "laboro.csv"
            laboro_manifest.write_text(
                "clip_id,audio_url,transcript,duration\n"
                f"laboro_001,file://{audio},こんにちは,1.0\n",
                encoding="utf-8",
            )
            laboro_registry = tmp_path / "laboro_registry.json"
            laboro_summary = download_laborotvspeech_access_plan(
                out_dir=tmp_path / "laboro",
                registry_path=laboro_registry,
                local_manifest_path=laboro_manifest,
                max_clips=1,
            )
            self.assertEqual(laboro_summary["registered_clip_count"], 1)


class VlmWindowTests(unittest.TestCase):
    def test_compute_vlm_window_caps_duration(self):
        utterance = Utterance(utt_id="u1", start=10.0, end=20.0, raw_text="long utterance")
        start, end = compute_vlm_window_times(utterance, pre_roll=3.0, post_roll=3.0, max_duration=8.0)
        self.assertEqual(end - start, 8.0)
        self.assertLessEqual(start, utterance.start)

    def test_plan_vlm_windows_and_command(self):
        utterance = Utterance(utt_id="u/1", start=2.0, end=3.0, raw_text="look at this", flags={"low_confidence": True})
        windows = plan_vlm_windows(
            [utterance],
            video_path="video.mp4",
            out_dir="/tmp/windows",
            clip_id="clip",
            pre_roll=1.0,
            post_roll=1.0,
            max_duration=5.0,
            include_audio=False,
        )
        self.assertEqual(windows[0].start, 1.0)
        command = build_vlm_window_command(windows[0])
        self.assertEqual(command[0], "ffmpeg")
        self.assertIn("-an", command)
        self.assertTrue(command[-1].endswith("u_1_vlm_window.mp4"))


class LlmRefinementTests(unittest.TestCase):
    def test_preservation_flags_large_change(self):
        report = assess_content_preservation("hello world", "completely different sentence")
        self.assertIn("high_word_difference", report.risk_flags)

    def test_dry_run_refinement(self):
        rows = refine_utterances_dry_run(
            [
                Utterance(
                    utt_id="u1",
                    start=0.0,
                    end=1.0,
                    raw_text="hello   world",
                )
            ]
        )
        self.assertEqual(rows[0]["subtitle_text"], "hello world")
        self.assertEqual(rows[0]["risk_flags"], [])


class SpeakerVerificationTests(unittest.TestCase):
    def test_cosine_similarity_and_verification(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        result = verify_embeddings(
            [1, 0],
            [0.9, 0.1],
            speaker_id="speaker_A",
            candidate_id="tse_A",
            threshold=0.8,
        )
        self.assertTrue(result.accepted)

    def test_verify_embedding_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            enroll = tmp_path / "enroll.json"
            candidate = tmp_path / "candidate.json"
            out = tmp_path / "result.json"
            write_json(enroll, {"embedding": [1, 0, 0]})
            write_json(candidate, {"xvector": [1, 0, 0]})
            result = verify_embedding_files(
                enrollment_path=enroll,
                candidate_path=candidate,
                speaker_id="speaker_A",
                candidate_id="extract_A",
                out_path=out,
            )
            self.assertTrue(result.accepted)
            self.assertTrue(out.exists())


class OverlapEvalTests(unittest.TestCase):
    def test_overlap_case_improves_after_separation(self):
        row = evaluate_overlap_case(
            OverlapCase(
                case_id="c1",
                start=0.0,
                end=1.0,
                speaker_id="speaker_A",
                ref_text="hello world",
                before_text="hello noise world",
                after_text="hello world",
                method="tse",
            )
        )
        self.assertTrue(row["wer_improved"])
        summary = aggregate_overlap_metrics([row])
        self.assertEqual(summary["wer_improved_count"], 1)


class ActiveSpeakerTests(unittest.TestCase):
    def test_normalize_and_attach_active_speaker(self):
        segments = normalize_active_speaker_data(
            {
                "segments": [
                    {"track_id": "face1", "start": 0.0, "end": 1.0, "score": 0.8},
                    {"track_id": "face2", "start": 0.0, "end": 1.0, "score": 0.2},
                ]
            }
        )
        attached = attach_active_speaker_evidence(
            [
                Utterance(
                    utt_id="u1",
                    start=0.0,
                    end=1.0,
                    raw_text="hello",
                )
            ],
            segments,
            track_to_speaker={"face1": "speaker_A", "face2": "speaker_B"},
        )
        self.assertEqual(attached[0].speaker_id, "speaker_A")
        self.assertIn("active_speaker_candidates", attached[0].flags)

    def test_active_speaker_eval(self):
        reference = normalize_active_speaker_data(
            [{"track_id": "face1", "speaker_id": "speaker_A", "start": 0.0, "end": 1.0, "score": 1.0}]
        )
        hypothesis = normalize_active_speaker_data(
            [{"track_id": "face1", "speaker_id": "speaker_A", "start": 0.0, "end": 1.0, "score": 0.9}]
        )
        result = evaluate_active_speaker_segments(reference, hypothesis, step_seconds=0.25)
        self.assertEqual(result["f1"], 1.0)


class DataRegistryTests(unittest.TestCase):
    def test_register_asset_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "video.mp4"
            video.write_bytes(b"fake-video")
            manifest = empty_asset_manifest(dataset_id="small_test")
            record = register_asset(
                video,
                asset_type="video",
                video_id="video",
                role="raw_video",
                language="ja",
            )
            add_asset_record(manifest, record)
            summary = summarize_asset_manifest(manifest)
            self.assertEqual(summary["counts_by_type"]["video"], 1)
            self.assertEqual(summary["missing_asset_ids"], [])
            self.assertIn("raw_video", asset_manifest_to_markdown(manifest))


class PilotPlanTests(unittest.TestCase):
    def test_build_pilot_plan_ready_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "clip.mp4"
            ref = tmp_path / "clip_ref.txt"
            enroll = tmp_path / "speaker.wav"
            video.write_bytes(b"video")
            ref.write_text("hello", encoding="utf-8")
            enroll.write_bytes(b"audio")
            manifest = empty_asset_manifest(dataset_id="pilot")
            for record in [
                register_asset(video, asset_type="video", role="raw_video", video_id="clip"),
                register_asset(ref, asset_type="transcript", role="reference_transcript", video_id="clip"),
                register_asset(enroll, asset_type="audio", role="enrollment_audio", speaker_id="speaker_A"),
            ]:
                add_asset_record(manifest, record)
            plan = build_pilot_plan(manifest)
            self.assertEqual(plan["clip_count"], 1)
            self.assertEqual(plan["ready_clip_count"], 1)


class QualityGateResultPackTests(unittest.TestCase):
    def test_quality_gate_and_result_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            text_metrics = tmp_path / "text.json"
            write_json(text_metrics, {"wer": 0.1, "cer": 0.05})
            spec = default_quality_gate_spec({"text": str(text_metrics)})
            gate = evaluate_quality_gate_spec(spec)
            self.assertTrue(gate["passed"])
            gate_path = tmp_path / "gate.json"
            write_json(gate_path, gate)
            pack = write_result_pack(
                pack_name="pilot",
                artifacts=[ArtifactEntry(label="text_metrics", path=str(text_metrics))],
                out_dir=tmp_path / "pack",
                quality_gate_path=gate_path,
            )
            self.assertEqual(pack["missing_required"], [])
            self.assertTrue((tmp_path / "pack" / "result_pack_index.md").exists())


class SmallDataDownloadTests(unittest.TestCase):
    def test_ami_url_and_words_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            words_dir = tmp_path / "words"
            words_dir.mkdir()
            xml = words_dir / "ES2002a.A.words.xml"
            xml.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/">
  <w nite:id="w1" starttime="0.10" endtime="0.40">hello</w>
  <w nite:id="w2" starttime="0.45" endtime="0.80">world</w>
</nite:root>
""",
                encoding="utf-8",
            )
            self.assertIn("ES2002a.Mix-Headset.wav", ami_audio_url("ES2002a"))
            words = parse_ami_words_xml(xml)
            self.assertEqual(words[0].speaker_candidates[0].speaker_id, "speaker_A")
            refs = derive_ami_reference(tmp_path, meeting_id="ES2002a", out_dir=tmp_path / "ref")
            self.assertTrue(Path(refs["reference_utterances"]).exists())

    def test_ava_csv_to_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "ava.csv"
            out = tmp_path / "segments.json"
            csv_path.write_text(
                "video_id,frame_timestamp,x1,y1,x2,y2,label,entity_id\n"
                "abc,1.00,0.1,0.2,0.3,0.4,SPEAKING_AND_AUDIBLE,track1\n",
                encoding="utf-8",
            )
            segments = ava_active_speaker_csv_to_segments(csv_path, out)
            self.assertEqual(segments[0]["score"], 1.0)
            self.assertTrue(out.exists())


class ColabPilotOrchestratorTests(unittest.TestCase):
    def load_orchestrator(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_colab_small_pilot.py"
        spec = importlib.util.spec_from_file_location("run_colab_small_pilot", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def test_choose_whisperx_model(self):
        module = self.load_orchestrator()
        self.assertEqual(module.choose_whisperx_model("auto", "NVIDIA T4"), "medium")
        self.assertEqual(module.choose_whisperx_model("auto", "NVIDIA L4"), "large-v3")
        self.assertEqual(module.choose_whisperx_model("small", "NVIDIA A100"), "small")

    def test_read_json_if_exists(self):
        module = self.load_orchestrator()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing = tmp_path / "missing.json"
            valid = tmp_path / "valid.json"
            broken = tmp_path / "broken.json"
            valid.write_text('{"ok": true}', encoding="utf-8")
            broken.write_text("{bad", encoding="utf-8")
            self.assertIsNone(module.read_json_if_exists(missing))
            self.assertEqual(module.read_json_if_exists(valid), {"ok": True})
            self.assertIsNone(module.read_json_if_exists(broken))

    def test_dynamic_video_preflight_writes_status(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_colab_dynamic_video_preflight.py"
        spec = importlib.util.spec_from_file_location("run_colab_dynamic_video_preflight", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project_root = tmp_path / "project"
            code_root = Path(__file__).resolve().parents[1]
            dynamic_root = project_root / "01_data" / "dynamic_video_pilot"
            registry = dynamic_root / "manifests" / "dynamic_clip_registry.json"
            status = module.write_dynamic_preflight(
                project_root=project_root,
                code_root=code_root,
                dynamic_root=dynamic_root,
                registry_path=registry,
                hf_token_env="HF_TOKEN",
            )
            self.assertTrue(status["success"])
            self.assertTrue(registry.exists())
            self.assertTrue((project_root / "05_results" / "dynamic_video_pilot" / "dynamic_video_preflight_status.json").exists())


class DynamicExperimentOrchestratorTests(unittest.TestCase):
    def load_orchestrator(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_dynamic_video_experiments.py"
        spec = importlib.util.spec_from_file_location("run_dynamic_video_experiments", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def test_language_filter_and_experiment_ids(self):
        module = self.load_orchestrator()
        self.assertEqual(module.normalize_experiment_ids(["b0,b1", "B5"]), {"B0", "B1", "B5"})
        self.assertEqual(module.asr_language(DynamicClipRecord(clip_id="ja", dataset_id="x", language="ja")), "ja")
        self.assertIsNone(module.asr_language(DynamicClipRecord(clip_id="multi", dataset_id="x", language="multi")))

    def test_select_vlm_targets_prefers_review_flags(self):
        module = self.load_orchestrator()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            utterances = [
                Utterance(utt_id="plain", start=0.0, end=1.0, raw_text="plain"),
                Utterance(utt_id="review", start=1.0, end=2.0, raw_text="review", flags={"needs_review": True}),
            ]
            source = tmp_path / "utterances.json"
            out = tmp_path / "targets.json"
            write_json(source, [utterance.to_dict() for utterance in utterances])
            module.select_vlm_targets(source, out, max_windows=1)
            selected = read_json(out)
            self.assertEqual(selected[0]["utt_id"], "review")

    def test_internal_run_function_call_keywords_match_signatures(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_dynamic_video_experiments.py"
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
        definitions = {
            node.name: {arg.arg for arg in node.args.kwonlyargs}
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("run_b")
        }
        checked_calls = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id not in definitions:
                continue
            checked_calls += 1
            kwargs = {kw.arg for kw in node.keywords if kw.arg is not None}
            self.assertTrue(kwargs <= definitions[node.func.id], f"{node.func.id} unexpected kwargs: {kwargs - definitions[node.func.id]}")
        self.assertGreaterEqual(checked_calls, 3)

    def test_full_run_completeness_flags_ready_partial_failed(self):
        module = self.load_orchestrator()
        rows = [
            {"clip_id": "ok", "experiment_id": "B0", "status": "completed", "notes": []},
            {"clip_id": "todo", "experiment_id": "B5", "status": "ready", "notes": ["missing model"]},
            {"clip_id": "na", "experiment_id": "B4", "status": "not_applicable", "notes": []},
        ]
        result = module.full_run_completeness(rows)
        self.assertFalse(result["passed"])
        self.assertEqual(result["problem_count"], 1)
        self.assertEqual(result["problem_rows"][0]["experiment_id"], "B5")

    def test_parse_command_json(self):
        module = self.load_orchestrator()
        self.assertEqual(module.parse_command_json('["python", "script.py"]', option_name="x"), ["python", "script.py"])
        with self.assertRaises(module.DynamicRunError):
            module.parse_command_json('"python script.py"', option_name="x")

    def test_b7_completion_uses_applicable_components(self):
        module = self.load_orchestrator()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            clip_work = tmp_path / "work"
            clip_result = tmp_path / "result"
            audio = tmp_path / "clip.wav"
            clean = tmp_path / "clean"
            audio.write_bytes(b"wav")
            clean.mkdir()
            for rel in [
                "B0_mixed_asr",
                "B1_asr_diarization",
                "B6_llm_refinement",
            ]:
                (clip_work / rel).mkdir(parents=True)
                write_json(
                    clip_work / rel / "utterances.json",
                    [Utterance(utt_id="u1", start=0.0, end=1.0, raw_text="hello", speaker_id="speaker_A").to_dict()],
                )
            sep_dir = clip_work / "B3_speech_separation" / "speechbrain_sepformer"
            sep_dir.mkdir(parents=True)
            (sep_dir / "separated_source_0.wav").write_bytes(b"wav")

            args = SimpleNamespace(
                run_name="run",
                create_previews=False,
                preview_experiment=None,
                max_preview_duration_seconds=None,
                separate_all_media=False,
                vlm_command=None,
                vlm_batch_command=None,
            )
            clip = DynamicClipRecord(
                clip_id="mix",
                dataset_id="minilibrimix",
                language="en",
                audio_path=str(audio),
                clean_sources_dir=str(clean),
            )
            row = module.run_b7(args=args, clip=clip, clip_work=clip_work, clip_result=clip_result, audio_path=audio)
            self.assertEqual(row["status"], "completed")
            self.assertFalse(row["metrics"]["applicable_components"]["B5"])
            self.assertEqual(row["metrics"]["missing_required_components"], [])


class CalibrationTests(unittest.TestCase):
    def test_calibrate_thresholds(self):
        report = calibrate_thresholds(
            [
                VerificationTrial("pos1", score=0.9, same_speaker=True),
                VerificationTrial("pos2", score=0.8, same_speaker=True),
                VerificationTrial("neg1", score=0.2, same_speaker=False),
                VerificationTrial("neg2", score=0.3, same_speaker=False),
            ]
        )
        self.assertEqual(report["positive_count"], 2)
        self.assertGreaterEqual(report["best_threshold"]["balanced_accuracy"], 1.0)


class SubtitleQualityTests(unittest.TestCase):
    def test_subtitle_quality_flags_fast_cue(self):
        result = evaluate_subtitle_quality(
            [
                Utterance(
                    utt_id="u1",
                    start=0.0,
                    end=0.5,
                    raw_text="this subtitle is much too long for this tiny window",
                )
            ],
            include_speaker=False,
        )
        self.assertEqual(result["summary"]["cue_count"], 1)
        self.assertGreater(result["summary"]["violation_count"], 0)
        self.assertIn("too_fast_cps", result["summary"]["flag_counts"])
        self.assertIn("this subtitle", result["rows"][0]["text"])

    def test_subtitle_quality_markdown_report(self):
        result = evaluate_subtitle_quality(
            [
                Utterance(
                    utt_id="u1",
                    start=0.0,
                    end=0.4,
                    raw_text="fast subtitle line",
                    speaker_id="speaker_A",
                )
            ],
            include_speaker=True,
        )
        report = subtitle_quality_to_markdown(result)
        self.assertIn("# Subtitle Quality Report", report)
        self.assertIn("too_fast_cps", report)
        self.assertIn("speaker_A", report)

    def test_postprocess_extends_into_available_gap(self):
        utterances = [
            Utterance(utt_id="u1", start=0.0, end=0.3, raw_text="short cue", speaker_id="speaker_A"),
            Utterance(utt_id="u2", start=2.0, end=2.5, raw_text="next cue", speaker_id="speaker_B"),
        ]
        processed = postprocess_subtitle_utterances(utterances, target_cps=17.0, min_duration=1.0)
        self.assertGreater(processed[0].end, 0.3)
        self.assertLess(processed[0].end, processed[1].start)

    def test_postprocess_merges_short_same_speaker_cues(self):
        utterances = [
            Utterance(utt_id="u1", start=0.0, end=0.3, raw_text="hello", speaker_id="speaker_A"),
            Utterance(utt_id="u2", start=0.4, end=0.7, raw_text="world", speaker_id="speaker_A"),
        ]
        before = max(subtitle_cps(item) for item in utterances)
        processed = postprocess_subtitle_utterances(utterances, merge_gap=0.2, target_cps=17.0, min_duration=1.0)
        self.assertEqual(len(processed), 1)
        self.assertIn("hello world", processed[0].raw_text)
        self.assertLess(subtitle_cps(processed[0]), before)

    def test_highlight_interval_f1(self):
        result = evaluate_highlight_intervals(
            [Interval(start=0.0, end=1.0)],
            [Interval(start=0.0, end=1.0)],
            step_seconds=0.25,
        )
        self.assertEqual(result["f1"], 1.0)


class InventoryExperimentTableTests(unittest.TestCase):
    def test_default_inventory(self):
        records = default_dataset_records()
        self.assertTrue(any(record.dataset_id == "librimix" for record in records))
        md = inventory_to_markdown(records)
        self.assertIn("LibriMix", md)

    def test_write_and_load_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inventory.json"
            write_default_inventory(path)
            records = load_inventory(path)
            self.assertGreater(len(records), 1)

    def test_experiment_table_and_win_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            b8 = tmp_path / "b8_metrics.json"
            b9 = tmp_path / "b9_metrics.json"
            write_json(b8, {"wer": 0.3, "highlight_f1": 0.4})
            write_json(b9, {"wer": 0.2, "highlight_f1": 0.5})
            spec = {
                "experiments": [
                    {"baseline_id": "B8", "run_id": "svc", "metric_paths": [str(b8)]},
                    {"baseline_id": "B9", "run_id": "ours", "metric_paths": [str(b9)]},
                ]
            }
            rows = collect_rows_from_spec(spec)
            out = tmp_path / "table.csv"
            write_experiment_csv(rows, out)
            self.assertTrue(out.exists())
            summary = summarize_win_conditions(rows)
            self.assertTrue(summary["comparisons"][0]["wer_beats_service"])
            self.assertTrue(summary["comparisons"][0]["highlight_f1_beats_service"])


if __name__ == "__main__":
    unittest.main()
