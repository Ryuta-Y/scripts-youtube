"""Command line interface for the research pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from .active_speaker import (
    attach_active_speaker_file,
    evaluate_active_speaker_file,
    normalize_active_speaker_file,
)
from .asr_eval import write_asr_eval, write_asr_eval_markdown
from .adapters.asr import normalize_whisperx_json
from .adapters.diarization import normalize_rttm
from .adapters.service import (
    create_service_candidate,
    normalize_assemblyai_response,
    normalize_deepgram_response,
)
from .calibration import calibrate_threshold_file
from .config import validate_config
from .data_registry import (
    add_asset_record,
    asset_manifest_to_markdown,
    load_asset_manifest,
    register_asset,
    save_asset_manifest,
    summarize_asset_manifest,
)
from .demo import create_demo_project
from .dataset_inventory import (
    inventory_to_markdown,
    load_inventory,
    write_default_inventory,
)
from .dynamic_clip_registry import (
    DynamicClipRecord,
    add_clip_record,
    clip_registry_to_markdown,
    load_clip_registry,
    save_clip_registry,
    summarize_clip_registry,
)
from .dynamic_video_download import (
    download_ava_active_speaker_video_pilot,
    download_jtubespeech_video_plan,
    download_laborotvspeech_access_plan,
    download_meld_video_pilot,
    download_minilibrimix_dynamic_pilot,
    download_racing_game_commentary_pilot,
    download_reazonspeech_audio_pilot,
)
from .experiment_table import (
    collect_rows_from_spec,
    summarize_win_conditions,
    write_experiment_csv,
    write_experiment_markdown,
)
from .fusion import fuse_words_and_turns
from .io import read_json, write_json
from .manifest import build_manifest, save_manifest, validate_manifest
from .metrics import cer, wer
from .overlap_eval import evaluate_overlap_file
from .paths import ProjectLayout, make_run_id
from .pilot_plan import write_pilot_plan
from .pipeline import (
    create_demo_words_turns,
    create_run_context,
    evaluate_text_pair,
    load_run_context,
    run_adjudication,
    run_asr_adapter,
    run_baseline_fusion,
    run_diarization_adapter,
    run_tse_adapter,
    write_run_report,
)
from .quality_gate import default_quality_gate_spec, evaluate_quality_gate_file
from .reference_subtitles import write_reference_subtitle_import
from .result_pack import ArtifactEntry, write_result_pack
from .review import review_items_from_utterances, write_review_queue
from .schemas import SpeakerProfile, load_turns, load_words
from .schemas import Utterance
from .speaker_verification import verify_embedding_files
from .small_data_download import download_ami_pilot, download_ava_labels_pilot, download_minilibrimix_pilot
from .subtitles import write_ass, write_script_markdown, write_srt
from .subtitle_postprocess import postprocess_subtitle_file
from .subtitle_quality import evaluate_highlight_files, evaluate_subtitle_quality_file, write_subtitle_quality_markdown
from .synthetic import MixSource, mix_wavs
from .vlm_windows import extract_vlm_windows, plan_vlm_windows, write_vlm_window_plan


def cmd_init(args: argparse.Namespace) -> int:
    layout = ProjectLayout.from_root(args.root)
    layout.create()
    print(layout.root)
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    speakers = []
    for item in args.speaker or []:
        speakers.append(SpeakerProfile.from_dict(read_json(item)))
    manifest = build_manifest(videos=args.video, speakers=speakers, language=args.language)
    save_manifest(args.out, manifest)
    print(args.out)
    return 0


def cmd_validate_manifest(args: argparse.Namespace) -> int:
    validate_manifest(read_json(args.manifest))
    print("ok")
    return 0


def cmd_validate_config(args: argparse.Namespace) -> int:
    validate_config(read_json(args.config))
    print("ok")
    return 0


def cmd_prepare_run(args: argparse.Namespace) -> int:
    layout = ProjectLayout.from_root(args.root)
    config = read_json(args.config) if args.config else {}
    run_id = args.run_id or make_run_id(args.label)
    run_dir = layout.create_run(run_id, config)
    print(run_dir)
    return 0


def cmd_prepare_experiment(args: argparse.Namespace) -> int:
    ctx = create_run_context(
        project_root=args.root,
        config_path=args.config,
        manifest_path=args.manifest,
        label=args.label,
        run_id=args.run_id,
    )
    print(ctx.run_dir)
    return 0


def _load_ctx_from_args(args: argparse.Namespace):
    return load_run_context(project_root=args.root, run_id=args.run_id)


def cmd_run_asr(args: argparse.Namespace) -> int:
    ctx = _load_ctx_from_args(args)
    candidate = run_asr_adapter(
        ctx,
        audio_path=args.audio,
        adapter_name=args.adapter_name,
        adapter_index=args.adapter_index,
        candidate_id=args.candidate_id,
    )
    print(candidate.payload_path)
    return 0


def cmd_run_diarization(args: argparse.Namespace) -> int:
    ctx = _load_ctx_from_args(args)
    candidate = run_diarization_adapter(
        ctx,
        audio_path=args.audio,
        adapter_name=args.adapter_name,
        adapter_index=args.adapter_index,
        candidate_id=args.candidate_id,
    )
    print(candidate.payload_path)
    return 0


def cmd_run_tse(args: argparse.Namespace) -> int:
    ctx = _load_ctx_from_args(args)
    candidate = run_tse_adapter(
        ctx,
        mixed_audio_path=args.mixed_audio,
        enrollment_audio_path=args.enrollment_audio,
        speaker_id=args.speaker_id,
        adapter_name=args.adapter_name,
        adapter_index=args.adapter_index,
        candidate_id=args.candidate_id,
    )
    print(candidate.payload_path)
    return 0


def cmd_fuse_run(args: argparse.Namespace) -> int:
    ctx = _load_ctx_from_args(args)
    out = run_baseline_fusion(
        ctx,
        words_path=args.words,
        turns_path=args.turns,
        video_id=args.video_id,
        max_gap=args.max_gap,
    )
    print(out)
    return 0


def cmd_adjudicate(args: argparse.Namespace) -> int:
    ctx = _load_ctx_from_args(args)
    out = run_adjudication(
        ctx,
        candidate_paths=args.candidate,
        item_id=args.item_id,
        min_score=args.min_score,
        min_margin=args.min_margin,
    )
    print(out)
    return 0


def cmd_eval_text(args: argparse.Namespace) -> int:
    ctx = _load_ctx_from_args(args)
    ref = Path(args.ref_file).read_text(encoding="utf-8") if args.ref_file else args.ref
    hyp = Path(args.hyp_file).read_text(encoding="utf-8") if args.hyp_file else args.hyp
    if ref is None or hyp is None:
        raise ValueError("provide --ref/--hyp or --ref-file/--hyp-file")
    out = evaluate_text_pair(ctx, ref_text=ref, hyp_text=hyp, output_name=args.output_name)
    print(out)
    return 0


def cmd_report_run(args: argparse.Namespace) -> int:
    ctx = _load_ctx_from_args(args)
    out = write_run_report(ctx)
    print(out)
    return 0


def cmd_export_subtitles(args: argparse.Namespace) -> int:
    utterances = [Utterance.from_dict(item) for item in read_json(args.utterances)]
    if args.format == "srt":
        out = write_srt(args.out, utterances, include_speaker=not args.no_speaker)
    elif args.format == "ass":
        out = write_ass(args.out, utterances, include_speaker=not args.no_speaker)
    else:
        raise ValueError(f"unsupported subtitle format: {args.format}")
    print(out)
    return 0


def cmd_export_subtitle_script(args: argparse.Namespace) -> int:
    utterances = [Utterance.from_dict(item) for item in read_json(args.utterances)]
    out = write_script_markdown(
        args.out,
        utterances,
        title=args.title,
        include_speaker=not args.no_speaker,
    )
    print(out)
    return 0


def cmd_review_queue(args: argparse.Namespace) -> int:
    utterances = [Utterance.from_dict(item) for item in read_json(args.utterances)]
    items = review_items_from_utterances(utterances)
    out = write_review_queue(args.out, items)
    print(out)
    return 0


def cmd_default_inventory(args: argparse.Namespace) -> int:
    write_default_inventory(args.out)
    if args.markdown_out:
        records = load_inventory(args.out)
        Path(args.markdown_out).write_text(inventory_to_markdown(records), encoding="utf-8")
    print(args.out)
    return 0


def cmd_experiment_table(args: argparse.Namespace) -> int:
    spec = read_json(args.spec)
    rows = collect_rows_from_spec(spec)
    if args.csv_out:
        write_experiment_csv(rows, args.csv_out)
    if args.markdown_out:
        write_experiment_markdown(rows, args.markdown_out)
    if args.win_summary_out:
        write_json(args.win_summary_out, summarize_win_conditions(rows))
    print({"rows": len(rows)})
    return 0


def _metadata_from_arg(value: str | None) -> dict:
    if not value:
        return {}
    path = Path(value)
    if path.exists():
        data = read_json(path)
    else:
        data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("metadata must be a JSON object")
    return data


def cmd_register_asset(args: argparse.Namespace) -> int:
    manifest = load_asset_manifest(args.manifest, dataset_id=args.dataset_id)
    record = register_asset(
        args.path,
        asset_type=args.asset_type,
        asset_id=args.asset_id,
        role=args.role,
        video_id=args.video_id,
        speaker_id=args.speaker_id,
        language=args.language,
        metadata=_metadata_from_arg(args.metadata),
        hash_file=not args.no_hash,
        require_exists=not args.allow_missing,
    )
    add_asset_record(manifest, record, replace=not args.no_replace)
    save_asset_manifest(args.manifest, manifest, check_files=not args.allow_missing)
    if args.markdown_out:
        Path(args.markdown_out).write_text(asset_manifest_to_markdown(manifest), encoding="utf-8")
    print(record.to_dict())
    return 0


def cmd_asset_summary(args: argparse.Namespace) -> int:
    manifest = load_asset_manifest(args.manifest)
    summary = summarize_asset_manifest(manifest)
    if args.out:
        write_json(args.out, summary)
    if args.markdown_out:
        Path(args.markdown_out).write_text(asset_manifest_to_markdown(manifest), encoding="utf-8")
    print(summary)
    return 0


def cmd_import_reference_subtitles(args: argparse.Namespace) -> int:
    utterances = write_reference_subtitle_import(
        args.input,
        args.out,
        video_id=args.video_id,
        speaker_prefix=not args.no_speaker_prefix,
        markdown_path=args.markdown_out,
        text_path=args.text_out,
        source=args.source,
    )
    print({"utterance_count": len(utterances), "out": args.out})
    return 0


def cmd_register_dynamic_clip(args: argparse.Namespace) -> int:
    registry = load_clip_registry(args.registry, project_id=args.project_id)
    record = DynamicClipRecord(
        clip_id=args.clip_id,
        dataset_id=args.dataset_id,
        language=args.language,
        video_path=args.video_path,
        audio_path=args.audio_path,
        reference_utterances_path=args.reference_utterances,
        reference_subtitle_path=args.reference_subtitle,
        reference_transcript_path=args.reference_transcript,
        speaker_labels_path=args.speaker_labels,
        active_speaker_path=args.active_speaker,
        enrollment_dir=args.enrollment_dir,
        clean_sources_dir=args.clean_sources_dir,
        difficulty=args.difficulty,
        domain=args.domain,
        license=args.license,
        source_url=args.source_url,
        metadata=_metadata_from_arg(args.metadata),
    )
    add_clip_record(registry, record, replace=not args.no_replace)
    save_clip_registry(args.registry, registry, check_files=args.check_files)
    if args.markdown_out:
        Path(args.markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")
    print(record.to_dict())
    return 0


def cmd_dynamic_clip_summary(args: argparse.Namespace) -> int:
    registry = load_clip_registry(args.registry)
    summary = summarize_clip_registry(registry)
    if args.out:
        write_json(args.out, summary)
    if args.markdown_out:
        Path(args.markdown_out).write_text(clip_registry_to_markdown(registry), encoding="utf-8")
    print(summary)
    return 0


def cmd_cut_vlm_windows(args: argparse.Namespace) -> int:
    utterances = [Utterance.from_dict(item) for item in read_json(args.utterances)]
    windows = plan_vlm_windows(
        utterances,
        video_path=args.video,
        out_dir=args.out_dir,
        clip_id=args.clip_id,
        pre_roll=args.pre_roll,
        post_roll=args.post_roll,
        max_duration=args.max_duration,
        include_audio=not args.no_audio,
        reason=args.reason,
        only_flagged=args.only_flagged,
    )
    write_vlm_window_plan(windows, args.plan_out)
    results = extract_vlm_windows(windows, dry_run=args.dry_run)
    if args.results_out:
        write_json(args.results_out, {"schema_version": "1.0", "window_count": len(results), "windows": results})
    print({"window_count": len(windows), "plan": args.plan_out, "dry_run": args.dry_run})
    return 0


def cmd_pilot_plan(args: argparse.Namespace) -> int:
    plan = write_pilot_plan(
        load_asset_manifest(args.asset_manifest),
        args.out,
        markdown_path=args.markdown_out,
        require_reference=not args.no_require_reference,
        require_enrollment=not args.no_require_enrollment,
        require_visual_assets=args.require_visual_assets,
        max_clips=args.max_clips,
    )
    print({"clip_count": plan["clip_count"], "ready_clip_count": plan["ready_clip_count"]})
    return 0


def _name_path_map(items: list[str] | None) -> dict[str, str]:
    result = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("expected NAME=PATH")
        name, path = item.split("=", 1)
        result[name] = path
    return result


def cmd_default_quality_gate(args: argparse.Namespace) -> int:
    spec = default_quality_gate_spec(_name_path_map(args.metric))
    write_json(args.out, spec)
    print(args.out)
    return 0


def cmd_quality_gate(args: argparse.Namespace) -> int:
    result = evaluate_quality_gate_file(args.spec, args.out)
    print({"passed": result["passed"], "required_failure_count": result["required_failure_count"]})
    return 0


def cmd_result_pack(args: argparse.Namespace) -> int:
    pack = write_result_pack(
        pack_name=args.name,
        artifacts=[ArtifactEntry.from_arg(item) for item in args.artifact],
        out_dir=args.out_dir,
        asset_manifest_path=args.asset_manifest,
        quality_gate_path=args.quality_gate,
        notes=args.notes or "",
        hash_files=not args.no_hash,
    )
    print({"pack_name": pack["pack_name"], "missing_required": pack["missing_required"]})
    return 0


def cmd_download_small_pilot(args: argparse.Namespace) -> int:
    if args.dataset == "ami":
        summary = download_ami_pilot(
            out_dir=args.out_dir,
            asset_manifest_path=args.asset_manifest,
            dataset_id=args.dataset_id or "ami_small_pilot",
            meeting_id=args.meeting_id,
            streams=args.stream,
            download_annotations=not args.no_annotations,
            extract_reference=not args.no_extract_reference,
            overwrite=args.overwrite,
            max_bytes=args.max_bytes,
        )
    elif args.dataset == "ava":
        summary = download_ava_labels_pilot(
            out_dir=args.out_dir,
            asset_manifest_path=args.asset_manifest,
            dataset_id=args.dataset_id or "ava_active_speaker_small_pilot",
            split=args.ava_split,
            extract=not args.no_extract,
            max_csv_files=args.ava_max_csv_files,
            overwrite=args.overwrite,
            max_bytes=args.max_bytes,
        )
    else:
        summary = download_minilibrimix_pilot(
            out_dir=args.out_dir,
            asset_manifest_path=args.asset_manifest,
            dataset_id=args.dataset_id or "minilibrimix_small_pilot",
            overwrite=args.overwrite,
            max_bytes=args.max_bytes,
        )
    if args.summary_out:
        write_json(args.summary_out, summary)
    print(summary["out_dir"])
    return 0


def cmd_download_dynamic_video_pilot(args: argparse.Namespace) -> int:
    try:
        if args.dataset == "meld":
            summary = download_meld_video_pilot(
                out_dir=args.out_dir,
                registry_path=args.registry,
                split=args.meld_split,
                max_dialogues=args.max_dialogues,
                max_clips=args.max_clips,
                min_speakers=args.min_speakers,
                download_videos=args.download_videos,
                annotation_url=args.annotation_url,
                raw_archive_url=args.raw_archive_url,
                overwrite=args.overwrite,
                max_bytes=args.max_bytes,
                markdown_out=args.markdown_out,
            )
        elif args.dataset == "jtubespeech":
            summary = download_jtubespeech_video_plan(
                out_dir=args.out_dir,
                registry_path=args.registry,
                language=args.language,
                month=args.jtubespeech_month,
                max_clips=args.max_clips,
                include_auto_subs=args.include_auto_subs,
                execute_ytdlp=args.execute_ytdlp,
                overwrite=args.overwrite,
                markdown_out=args.markdown_out,
            )
        elif args.dataset == "ava_active_speaker":
            summary = download_ava_active_speaker_video_pilot(
                out_dir=args.out_dir,
                registry_path=args.registry,
                max_clips=args.max_clips,
                download_videos=args.download_videos,
                overwrite=args.overwrite,
                max_bytes=args.max_bytes if args.max_bytes is not None else 2_000_000_000,
                markdown_out=args.markdown_out,
            )
        elif args.dataset == "minilibrimix":
            summary = download_minilibrimix_dynamic_pilot(
                out_dir=args.out_dir,
                registry_path=args.registry,
                max_clips=args.max_clips,
                download_archive=args.download_archive,
                overwrite=args.overwrite,
                max_bytes=args.max_bytes if args.max_bytes is not None else 1_000_000_000,
                markdown_out=args.markdown_out,
            )
        elif args.dataset == "reazonspeech":
            summary = download_reazonspeech_audio_pilot(
                out_dir=args.out_dir,
                registry_path=args.registry,
                config_name=args.hf_config,
                split=args.hf_split,
                max_clips=args.max_clips,
                execute_hf=args.execute_hf,
                hf_token=args.hf_token,
                markdown_out=args.markdown_out,
            )
        elif args.dataset == "racing_game_commentary":
            summary = download_racing_game_commentary_pilot(
                out_dir=args.out_dir,
                registry_path=args.registry,
                url_manifest_path=args.url_manifest,
                max_clips=args.max_clips,
                overwrite=args.overwrite,
                max_bytes=args.max_bytes if args.max_bytes is not None else 2_000_000_000,
                markdown_out=args.markdown_out,
            )
        elif args.dataset == "laborotvspeech":
            summary = download_laborotvspeech_access_plan(
                out_dir=args.out_dir,
                registry_path=args.registry,
                local_manifest_path=args.url_manifest,
                max_clips=args.max_clips,
                overwrite=args.overwrite,
                max_bytes=args.max_bytes if args.max_bytes is not None else 1_000_000_000,
                markdown_out=args.markdown_out,
            )
        else:
            raise ValueError(f"unsupported dynamic video dataset: {args.dataset}")
    except Exception as exc:
        if not args.soft_fail:
            raise
        summary = {
            "schema_version": "1.0",
            "success": False,
            "dataset": args.dataset,
            "out_dir": args.out_dir,
            "registry": args.registry,
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "notes": [
                "soft_fail=true prevented this dataset failure from stopping the Colab run.",
                "Check dataset access, local manifest paths, network availability, and accepted licenses/terms.",
            ],
        }
    if args.summary_out:
        write_json(args.summary_out, summary)
    print(summary["out_dir"])
    return 0


def cmd_verify_embeddings(args: argparse.Namespace) -> int:
    result = verify_embedding_files(
        enrollment_path=args.enrollment,
        candidate_path=args.candidate,
        speaker_id=args.speaker_id,
        candidate_id=args.candidate_id,
        threshold=args.threshold,
        out_path=args.out,
    )
    print(result.to_dict())
    return 0


def cmd_calibrate_speaker_threshold(args: argparse.Namespace) -> int:
    result = calibrate_threshold_file(args.trials, args.out, objective=args.objective)
    print(result["best_threshold"])
    return 0


def cmd_overlap_eval(args: argparse.Namespace) -> int:
    result = evaluate_overlap_file(args.cases, args.out)
    print(result["summary"])
    return 0


def cmd_normalize_active_speaker(args: argparse.Namespace) -> int:
    normalize_active_speaker_file(args.input, args.out, source=args.source)
    print(args.out)
    return 0


def cmd_active_speaker_eval(args: argparse.Namespace) -> int:
    result = evaluate_active_speaker_file(
        reference_path=args.reference,
        hypothesis_path=args.hypothesis,
        out_path=args.out,
        track_map_path=args.track_map,
        step_seconds=args.step_seconds,
        threshold=args.threshold,
    )
    print(result)
    return 0


def cmd_attach_active_speaker(args: argparse.Namespace) -> int:
    attach_active_speaker_file(
        utterances_path=args.utterances,
        segments_path=args.segments,
        out_path=args.out,
        track_map_path=args.track_map,
        assignment_threshold=args.assignment_threshold,
    )
    print(args.out)
    return 0


def cmd_subtitle_quality(args: argparse.Namespace) -> int:
    result = evaluate_subtitle_quality_file(
        args.utterances,
        args.out,
        include_speaker=not args.no_speaker,
        line_width=args.line_width,
        max_lines=args.max_lines,
        max_cps=args.max_cps,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        min_gap=args.min_gap,
    )
    if args.markdown_out:
        write_subtitle_quality_markdown(result, args.markdown_out, max_rows=args.markdown_max_rows)
    print(result["summary"])
    return 0


def cmd_highlight_eval(args: argparse.Namespace) -> int:
    result = evaluate_highlight_files(
        args.reference,
        args.prediction,
        args.out,
        step_seconds=args.step_seconds,
    )
    print(result)
    return 0


def cmd_create_demo(args: argparse.Namespace) -> int:
    result = create_demo_project(args.root)
    write_json(args.out, result)
    print(args.out)
    return 0


def cmd_demo_words(args: argparse.Namespace) -> int:
    result = create_demo_words_turns(args.out_dir)
    print(result)
    return 0


def cmd_fuse(args: argparse.Namespace) -> int:
    words = load_words(read_json(args.words))
    turns = load_turns(read_json(args.turns))
    utterances = fuse_words_and_turns(words, turns, video_id=args.video_id, max_gap=args.max_gap)
    write_json(args.out, [item.to_dict() for item in utterances])
    print(args.out)
    return 0


def cmd_postprocess_subtitles(args: argparse.Namespace) -> int:
    postprocess_subtitle_file(
        args.utterances,
        args.out,
        merge_gap=args.merge_gap,
        target_cps=args.target_cps,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        min_gap=args.min_gap,
        include_speaker=not args.no_speaker,
    )
    print(args.out)
    return 0


def cmd_eval_asr(args: argparse.Namespace) -> int:
    result = write_asr_eval(
        args.out,
        reference_words=args.reference_words,
        reference_utterances=args.reference_utterances,
        hypothesis_words=args.hypothesis_words,
        hypothesis_utterances=args.hypothesis_utterances,
    )
    if args.markdown_out:
        write_asr_eval_markdown(result, args.markdown_out)
    print(result)
    return 0


def cmd_wer(args: argparse.Namespace) -> int:
    result = {
        "wer": wer(args.ref, args.hyp),
        "cer": cer(args.ref, args.hyp),
    }
    if args.out:
        write_json(args.out, result)
    print(result)
    return 0


def _parse_source(value: str) -> MixSource:
    parts = value.split(":")
    if len(parts) == 1:
        return MixSource(path=parts[0])
    path = parts[0]
    gain = float(parts[1]) if len(parts) > 1 and parts[1] else 1.0
    offset = float(parts[2]) if len(parts) > 2 and parts[2] else 0.0
    label = parts[3] if len(parts) > 3 and parts[3] else Path(path).stem
    return MixSource(path=path, gain=gain, offset_seconds=offset, label=label)


def cmd_mix_wav(args: argparse.Namespace) -> int:
    sources = [_parse_source(item) for item in args.source]
    mix_wavs(sources, args.out, normalize_peak=args.normalize_peak, manifest_path=args.manifest_out)
    print(args.out)
    return 0


def cmd_normalize_whisperx(args: argparse.Namespace) -> int:
    normalize_whisperx_json(args.input, args.out)
    print(args.out)
    return 0


def cmd_normalize_rttm(args: argparse.Namespace) -> int:
    normalize_rttm(args.input, args.out, source=args.source)
    print(args.out)
    return 0


def cmd_normalize_service(args: argparse.Namespace) -> int:
    if args.service == "assemblyai":
        normalize_assemblyai_response(args.input, args.out)
    elif args.service == "deepgram":
        normalize_deepgram_response(args.input, args.out)
    else:
        raise ValueError(f"unsupported service: {args.service}")
    if args.candidate_out:
        candidate = create_service_candidate(
            service_name=args.service,
            model_name=args.model_name,
            raw_response_path=args.input,
            normalized_payload_path=args.out,
            output_usage_path=args.usage_out,
            candidate_id=args.candidate_id,
            privacy_allowed=args.privacy_allowed,
            api_region=args.api_region,
            free_quota_status=args.free_quota_status,
            estimated_cost_usd=args.estimated_cost_usd,
        )
        write_json(args.candidate_out, candidate.to_dict())
    print(args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ysub")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init")
    p.add_argument("--root", required=True)
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("create-manifest")
    p.add_argument("--video", action="append", required=True)
    p.add_argument("--speaker", action="append")
    p.add_argument("--language")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("validate-manifest")
    p.add_argument("--manifest", required=True)
    p.set_defaults(func=cmd_validate_manifest)

    p = sub.add_parser("validate-config")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_validate_config)

    p = sub.add_parser("prepare-run")
    p.add_argument("--root", required=True)
    p.add_argument("--label", default="run")
    p.add_argument("--run-id")
    p.add_argument("--config")
    p.set_defaults(func=cmd_prepare_run)

    p = sub.add_parser("prepare-experiment")
    p.add_argument("--root", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--manifest")
    p.add_argument("--label")
    p.add_argument("--run-id")
    p.set_defaults(func=cmd_prepare_experiment)

    p = sub.add_parser("run-asr")
    p.add_argument("--root", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--adapter-name")
    p.add_argument("--adapter-index", type=int, default=0)
    p.add_argument("--candidate-id")
    p.set_defaults(func=cmd_run_asr)

    p = sub.add_parser("run-diarization")
    p.add_argument("--root", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--adapter-name")
    p.add_argument("--adapter-index", type=int, default=0)
    p.add_argument("--candidate-id")
    p.set_defaults(func=cmd_run_diarization)

    p = sub.add_parser("run-tse")
    p.add_argument("--root", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--mixed-audio", required=True)
    p.add_argument("--enrollment-audio", required=True)
    p.add_argument("--speaker-id", required=True)
    p.add_argument("--adapter-name")
    p.add_argument("--adapter-index", type=int, default=0)
    p.add_argument("--candidate-id")
    p.set_defaults(func=cmd_run_tse)

    p = sub.add_parser("fuse-run")
    p.add_argument("--root", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--words", required=True)
    p.add_argument("--turns", required=True)
    p.add_argument("--video-id", default="video")
    p.add_argument("--max-gap", type=float, default=0.8)
    p.set_defaults(func=cmd_fuse_run)

    p = sub.add_parser("adjudicate")
    p.add_argument("--root", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--candidate", action="append", required=True)
    p.add_argument("--item-id", default="global")
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--min-margin", type=float, default=0.05)
    p.set_defaults(func=cmd_adjudicate)

    p = sub.add_parser("eval-text")
    p.add_argument("--root", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ref")
    p.add_argument("--hyp")
    p.add_argument("--ref-file")
    p.add_argument("--hyp-file")
    p.add_argument("--output-name", default="text_metrics")
    p.set_defaults(func=cmd_eval_text)

    p = sub.add_parser("report-run")
    p.add_argument("--root", required=True)
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_report_run)

    p = sub.add_parser("export-subtitles")
    p.add_argument("--utterances", required=True)
    p.add_argument("--format", choices=["srt", "ass"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-speaker", action="store_true")
    p.set_defaults(func=cmd_export_subtitles)

    p = sub.add_parser("export-subtitle-script")
    p.add_argument("--utterances", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="Generated Subtitle Script")
    p.add_argument("--no-speaker", action="store_true")
    p.set_defaults(func=cmd_export_subtitle_script)

    p = sub.add_parser("review-queue")
    p.add_argument("--utterances", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_review_queue)

    p = sub.add_parser("default-inventory")
    p.add_argument("--out", required=True)
    p.add_argument("--markdown-out")
    p.set_defaults(func=cmd_default_inventory)

    p = sub.add_parser("experiment-table")
    p.add_argument("--spec", required=True)
    p.add_argument("--csv-out")
    p.add_argument("--markdown-out")
    p.add_argument("--win-summary-out")
    p.set_defaults(func=cmd_experiment_table)

    p = sub.add_parser("register-asset")
    p.add_argument("--manifest", required=True)
    p.add_argument("--dataset-id")
    p.add_argument("--path", required=True)
    p.add_argument("--asset-type", required=True)
    p.add_argument("--asset-id")
    p.add_argument("--role")
    p.add_argument("--video-id")
    p.add_argument("--speaker-id")
    p.add_argument("--language")
    p.add_argument("--metadata")
    p.add_argument("--markdown-out")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--no-replace", action="store_true")
    p.set_defaults(func=cmd_register_asset)

    p = sub.add_parser("asset-summary")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out")
    p.add_argument("--markdown-out")
    p.set_defaults(func=cmd_asset_summary)

    p = sub.add_parser("import-reference-subtitles")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--video-id", default="video")
    p.add_argument("--source", default="reference_subtitle")
    p.add_argument("--markdown-out")
    p.add_argument("--text-out")
    p.add_argument("--no-speaker-prefix", action="store_true")
    p.set_defaults(func=cmd_import_reference_subtitles)

    p = sub.add_parser("register-dynamic-clip")
    p.add_argument("--registry", required=True)
    p.add_argument("--project-id", default="dynamic_video_pilot")
    p.add_argument("--clip-id", required=True)
    p.add_argument("--dataset-id", required=True)
    p.add_argument("--language")
    p.add_argument("--video-path")
    p.add_argument("--audio-path")
    p.add_argument("--reference-utterances")
    p.add_argument("--reference-subtitle")
    p.add_argument("--reference-transcript")
    p.add_argument("--speaker-labels")
    p.add_argument("--active-speaker")
    p.add_argument("--enrollment-dir")
    p.add_argument("--clean-sources-dir")
    p.add_argument("--difficulty")
    p.add_argument("--domain")
    p.add_argument("--license")
    p.add_argument("--source-url")
    p.add_argument("--metadata")
    p.add_argument("--markdown-out")
    p.add_argument("--check-files", action="store_true")
    p.add_argument("--no-replace", action="store_true")
    p.set_defaults(func=cmd_register_dynamic_clip)

    p = sub.add_parser("dynamic-clip-summary")
    p.add_argument("--registry", required=True)
    p.add_argument("--out")
    p.add_argument("--markdown-out")
    p.set_defaults(func=cmd_dynamic_clip_summary)

    p = sub.add_parser("cut-vlm-windows")
    p.add_argument("--video", required=True)
    p.add_argument("--utterances", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--clip-id", default="clip")
    p.add_argument("--plan-out", required=True)
    p.add_argument("--results-out")
    p.add_argument("--pre-roll", type=float, default=3.0)
    p.add_argument("--post-roll", type=float, default=3.0)
    p.add_argument("--max-duration", type=float, default=12.0)
    p.add_argument("--reason", default="uncertainty_context")
    p.add_argument("--only-flagged", action="store_true")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_cut_vlm_windows)

    p = sub.add_parser("pilot-plan")
    p.add_argument("--asset-manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--markdown-out")
    p.add_argument("--no-require-reference", action="store_true")
    p.add_argument("--no-require-enrollment", action="store_true")
    p.add_argument("--require-visual-assets", action="store_true")
    p.add_argument("--max-clips", type=int)
    p.set_defaults(func=cmd_pilot_plan)

    p = sub.add_parser("default-quality-gate")
    p.add_argument("--metric", action="append", help="Metric binding as NAME=PATH")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_default_quality_gate)

    p = sub.add_parser("quality-gate")
    p.add_argument("--spec", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_quality_gate)

    p = sub.add_parser("result-pack")
    p.add_argument("--name", required=True)
    p.add_argument("--artifact", action="append", required=True, help="Artifact as LABEL=PATH")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--asset-manifest")
    p.add_argument("--quality-gate")
    p.add_argument("--notes")
    p.add_argument("--no-hash", action="store_true")
    p.set_defaults(func=cmd_result_pack)

    p = sub.add_parser("download-small-pilot")
    p.add_argument("--dataset", choices=["ami", "ava", "minilibrimix"], default="ami")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--asset-manifest", required=True)
    p.add_argument("--dataset-id")
    p.add_argument("--summary-out")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-bytes", type=int)
    p.add_argument("--meeting-id", default="ES2002a")
    p.add_argument("--stream", action="append")
    p.add_argument("--no-annotations", action="store_true")
    p.add_argument("--no-extract-reference", action="store_true")
    p.add_argument("--ava-split", choices=["train", "val", "speech"], default="val")
    p.add_argument("--ava-max-csv-files", type=int, default=1)
    p.add_argument("--no-extract", action="store_true")
    p.set_defaults(func=cmd_download_small_pilot)

    p = sub.add_parser("download-dynamic-video-pilot")
    p.add_argument(
        "--dataset",
        choices=[
            "meld",
            "jtubespeech",
            "ava_active_speaker",
            "minilibrimix",
            "reazonspeech",
            "racing_game_commentary",
            "laborotvspeech",
        ],
        default="meld",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--registry", required=True)
    p.add_argument("--summary-out")
    p.add_argument("--markdown-out")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-bytes", type=int)
    p.add_argument("--max-clips", type=int, default=6)
    p.add_argument("--download-videos", action="store_true", help="Actually download/extract video files when the dataset supports it.")
    p.add_argument("--download-archive", action="store_true", help="Download and extract archive-based audio/separation datasets.")
    p.add_argument("--meld-split", choices=["train", "dev", "test"], default="dev")
    p.add_argument("--max-dialogues", type=int, default=1)
    p.add_argument("--min-speakers", type=int, default=2)
    p.add_argument("--annotation-url")
    p.add_argument("--raw-archive-url", default="https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz")
    p.add_argument("--language", default="ja")
    p.add_argument("--jtubespeech-month", default="202103")
    p.add_argument("--include-auto-subs", action="store_true")
    p.add_argument("--execute-ytdlp", action="store_true")
    p.add_argument("--execute-hf", action="store_true")
    p.add_argument("--hf-config", default="tiny")
    p.add_argument("--hf-split", default="train")
    p.add_argument("--hf-token")
    p.add_argument("--url-manifest")
    p.add_argument("--soft-fail", action="store_true")
    p.set_defaults(func=cmd_download_dynamic_video_pilot)

    p = sub.add_parser("verify-embeddings")
    p.add_argument("--enrollment", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--speaker-id", required=True)
    p.add_argument("--candidate-id", default="embedding_verification")
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_verify_embeddings)

    p = sub.add_parser("calibrate-speaker-threshold")
    p.add_argument("--trials", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--objective", choices=["balanced_accuracy", "f1", "accuracy"], default="balanced_accuracy")
    p.set_defaults(func=cmd_calibrate_speaker_threshold)

    p = sub.add_parser("overlap-eval")
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_overlap_eval)

    p = sub.add_parser("normalize-active-speaker")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--source", default="active_speaker")
    p.set_defaults(func=cmd_normalize_active_speaker)

    p = sub.add_parser("active-speaker-eval")
    p.add_argument("--reference", required=True)
    p.add_argument("--hypothesis", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--track-map")
    p.add_argument("--step-seconds", type=float, default=0.1)
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_active_speaker_eval)

    p = sub.add_parser("attach-active-speaker")
    p.add_argument("--utterances", required=True)
    p.add_argument("--segments", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--track-map")
    p.add_argument("--assignment-threshold", type=float, default=0.45)
    p.set_defaults(func=cmd_attach_active_speaker)

    p = sub.add_parser("subtitle-quality")
    p.add_argument("--utterances", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-speaker", action="store_true")
    p.add_argument("--line-width", type=int, default=34)
    p.add_argument("--max-lines", type=int, default=2)
    p.add_argument("--max-cps", type=float, default=17.0)
    p.add_argument("--min-duration", type=float, default=0.7)
    p.add_argument("--max-duration", type=float, default=7.0)
    p.add_argument("--min-gap", type=float, default=0.04)
    p.add_argument("--markdown-out")
    p.add_argument("--markdown-max-rows", type=int, default=30)
    p.set_defaults(func=cmd_subtitle_quality)

    p = sub.add_parser("highlight-eval")
    p.add_argument("--reference", required=True)
    p.add_argument("--prediction", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step-seconds", type=float, default=0.1)
    p.set_defaults(func=cmd_highlight_eval)

    p = sub.add_parser("create-demo")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_create_demo)

    p = sub.add_parser("create-demo-words")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_demo_words)

    p = sub.add_parser("fuse")
    p.add_argument("--words", required=True)
    p.add_argument("--turns", required=True)
    p.add_argument("--video-id", default="video")
    p.add_argument("--max-gap", type=float, default=0.8)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_fuse)

    p = sub.add_parser("postprocess-subtitles")
    p.add_argument("--utterances", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--merge-gap", type=float, default=0.35)
    p.add_argument("--target-cps", type=float, default=17.0)
    p.add_argument("--min-duration", type=float, default=1.0)
    p.add_argument("--max-duration", type=float, default=7.0)
    p.add_argument("--min-gap", type=float, default=0.04)
    p.add_argument("--no-speaker", action="store_true")
    p.set_defaults(func=cmd_postprocess_subtitles)

    p = sub.add_parser("eval-asr")
    p.add_argument("--reference-words")
    p.add_argument("--reference-utterances")
    p.add_argument("--hypothesis-words")
    p.add_argument("--hypothesis-utterances")
    p.add_argument("--out", required=True)
    p.add_argument("--markdown-out")
    p.set_defaults(func=cmd_eval_asr)

    p = sub.add_parser("wer")
    p.add_argument("--ref", required=True)
    p.add_argument("--hyp", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_wer)

    p = sub.add_parser("mix-wav")
    p.add_argument("--source", action="append", required=True, help="path[:gain[:offset_seconds[:label]]]")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest-out")
    p.add_argument("--normalize-peak", type=float, default=0.95)
    p.set_defaults(func=cmd_mix_wav)

    p = sub.add_parser("normalize-whisperx")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_normalize_whisperx)

    p = sub.add_parser("normalize-rttm")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--source", default="rttm")
    p.set_defaults(func=cmd_normalize_rttm)

    p = sub.add_parser("normalize-service")
    p.add_argument("--service", choices=["assemblyai", "deepgram"], required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--candidate-out")
    p.add_argument("--usage-out", default="service_usage.json")
    p.add_argument("--candidate-id", default="service_candidate")
    p.add_argument("--model-name", default="unknown")
    p.add_argument("--api-region")
    p.add_argument("--free-quota-status")
    p.add_argument("--estimated-cost-usd", type=float)
    p.add_argument("--privacy-allowed", action="store_true")
    p.set_defaults(func=cmd_normalize_service)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # pragma: no cover - CLI safety net
        print(f"ysub error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
