"""Phase 2 & 3: NVIDIA DeepStream Vehicle Analytics with PostgreSQL Crossing Event Storage.

This module builds and runs a GStreamer/DeepStream pipeline that:
1. Ingests the MediaMTX RTSP stream (default: rtsp://localhost:8554/traffic).
2. Batches frames with nvstreammux.
3. Detects vehicles using a primary nvinfer element (PGIE).
4. Tracks vehicles across frames using nvtracker with NvDCF.
5. Classifies vehicle color using a separate secondary nvinfer element (SGIE).
6. Detects line-crossing events (IN / OUT) via a custom nvdsosd pad probe.
7. Enqueues actual line-crossing events to an asynchronous PostgreSQL writer.
"""

from __future__ import annotations

import argparse
import configparser
import json
import logging
import sys
from pathlib import Path

try:
    from .db_writer import DatabaseConfig, VehicleEventWriter, load_dotenv_if_present
    from .line_counter import LineCounter, load_line_config
except ImportError:
    from db_writer import DatabaseConfig, VehicleEventWriter, load_dotenv_if_present
    from line_counter import LineCounter, load_line_config

BASE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = BASE_DIR / "configs"

DEFAULT_RTSP_URL = "rtsp://localhost:8554/traffic"
DEFAULT_PGIE_CONFIG = CONFIGS_DIR / "pgie_vehicle_config.txt"
DEFAULT_SGIE_CONFIG = CONFIGS_DIR / "sgie_color_config.txt"
DEFAULT_TRACKER_CONFIG = CONFIGS_DIR / "tracker_nvdcf_config.yml"
DEFAULT_LINE_CONFIG = CONFIGS_DIR / "line_config.json"
DEFAULT_ENV_FILE = BASE_DIR.parent / ".env"
DEFAULT_TRACKER_LIB = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the DeepStream Phase 2 pipeline."""
    parser = argparse.ArgumentParser(
        description="NVIDIA DeepStream Phase 2: Vehicle Detection, NvDCF Tracking, and Color Classification"
    )
    parser.add_argument(
        "--rtsp-url",
        default=DEFAULT_RTSP_URL,
        help=f"Input RTSP stream URL (default: {DEFAULT_RTSP_URL})",
    )
    parser.add_argument(
        "--pgie-config",
        type=Path,
        default=DEFAULT_PGIE_CONFIG,
        help="Path to primary vehicle detector nvinfer config",
    )
    parser.add_argument(
        "--sgie-config",
        type=Path,
        default=DEFAULT_SGIE_CONFIG,
        help="Path to secondary color classifier nvinfer config",
    )
    parser.add_argument(
        "--tracker-config",
        type=Path,
        default=DEFAULT_TRACKER_CONFIG,
        help="Path to NvDCF tracker YAML configuration",
    )
    parser.add_argument(
        "--line-config",
        type=Path,
        default=DEFAULT_LINE_CONFIG,
        help="Path to virtual line-crossing JSON configuration",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="Path to .env file containing PostgreSQL settings",
    )
    parser.add_argument(
        "--tracker-lib",
        default=DEFAULT_TRACKER_LIB,
        help="Path to DeepStream multi-object tracker shared library (.so)",
    )
    parser.add_argument("--width", type=int, default=1920, help="nvstreammux frame width")
    parser.add_argument("--height", type=int, default=1080, help="nvstreammux frame height")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Use fakesink instead of nveglglessink (for headless Linux environments)",
    )
    return parser.parse_args()


def import_deepstream_runtime():
    """Import GStreamer and NVIDIA DeepStream Python bindings, failing clearly if absent."""
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import GLib, Gst
        import pyds
    except (ImportError, ValueError) as exc:
        raise RuntimeError(
            "NVIDIA DeepStream Python runtime (PyGObject/GStreamer 1.0 and pyds) is not available "
            "in this environment. Run this script on a supported Linux machine with NVIDIA GPU, "
            "TensorRT, DeepStream SDK, and pyds installed."
        ) from exc

    return GLib, Gst, pyds


def _resolve_config_path(config_path: Path, raw_value: str) -> Path:
    """Resolve model/label paths relative to the nvinfer config file directory."""
    candidate = Path(raw_value.strip())
    if candidate.is_absolute():
        return candidate
    return (config_path.parent / candidate).resolve()


def validate_nvinfer_assets(config_path: Path, stage_name: str) -> list[str]:
    """Check that an nvinfer config and its referenced model/label files exist."""
    if not config_path.is_file():
        return [f"{stage_name} config not found: {config_path}"]

    parser = configparser.ConfigParser()
    parser.read(config_path, encoding="utf-8")
    if not parser.has_section("property"):
        return [f"{stage_name} config is missing [property] section: {config_path}"]

    props = parser["property"]
    errors: list[str] = []

    model_keys = ("onnx-file", "model-file", "tlt-encoded-model", "model-engine-file")
    configured_models = [
        (key, _resolve_config_path(config_path, props[key]))
        for key in model_keys
        if key in props and props[key].strip()
    ]
    if not configured_models:
        errors.append(f"{stage_name} config has no model file path configured: {config_path}")
    elif not any(path.is_file() for _, path in configured_models):
        expected = ", ".join(f"{key}={path}" for key, path in configured_models)
        errors.append(
            f"{stage_name} model weights/engine file not found ({expected}). "
            "Supply actual NVIDIA/ONNX model files before running."
        )

    if "labelfile-path" in props and props["labelfile-path"].strip():
        label_path = _resolve_config_path(config_path, props["labelfile-path"])
        if not label_path.is_file():
            errors.append(f"{stage_name} label file not found: {label_path}")

    return errors


def validate_runtime_inputs(args: argparse.Namespace) -> LineCounter:
    """Verify configs, tracker library, model assets, and return an initialized LineCounter."""
    errors: list[str] = []

    if not args.tracker_config.is_file():
        errors.append(f"NvDCF tracker config not found: {args.tracker_config}")
    if not Path(args.tracker_lib).is_file():
        errors.append(f"DeepStream tracker library not found: {args.tracker_lib}")

    line_counter: LineCounter | None = None
    try:
        line_config = load_line_config(args.line_config)
        line_counter = LineCounter(line_config)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        errors.append(str(exc))

    errors.extend(validate_nvinfer_assets(args.pgie_config, "PGIE (vehicle detector)"))
    errors.extend(validate_nvinfer_assets(args.sgie_config, "SGIE (color classifier)"))

    if errors or line_counter is None:
        formatted = "\n  - ".join(errors)
        raise FileNotFoundError(f"Cannot start DeepStream pipeline:\n  - {formatted}")

    return line_counter


def extract_vehicle_color(obj_meta, pyds) -> str | None:
    """Read the secondary classifier label (vehicle color) attached to a tracked object."""
    l_class = obj_meta.classifier_meta_list
    while l_class is not None:
        try:
            class_meta = pyds.NvDsClassifierMeta.cast(l_class.data)
        except StopIteration:
            break

        l_label = class_meta.label_info_list
        while l_label is not None:
            try:
                label_info = pyds.NvDsLabelInfo.cast(l_label.data)
            except StopIteration:
                break

            if label_info.result_label:
                return label_info.result_label

            try:
                l_label = l_label.next
            except StopIteration:
                break

        try:
            l_class = l_class.next
        except StopIteration:
            break

    return None


def _attach_line_osd(batch_meta, frame_meta, line_counter: LineCounter, pyds) -> None:
    """Draw the configured counting line and live IN/OUT totals via nvdsosd."""
    display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
    display_meta.num_lines = 1
    line_params = display_meta.line_params[0]
    line_params.x1 = int(round(line_counter.config.x1))
    line_params.y1 = int(round(line_counter.config.y1))
    line_params.x2 = int(round(line_counter.config.x2))
    line_params.y2 = int(round(line_counter.config.y2))
    line_params.line_width = 3
    line_params.line_color.set(1.0, 0.2, 0.0, 1.0)

    display_meta.num_labels = 1
    text_params = display_meta.text_params[0]
    text_params.display_text = (
        f"IN: {line_counter.in_count}  OUT: {line_counter.out_count}"
    )
    text_params.x_offset = 20
    text_params.y_offset = 20
    text_params.font_params.font_name = "Serif"
    text_params.font_params.font_size = 16
    text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
    text_params.set_bg_clr = 1
    text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.7)

    pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)


def make_osd_sink_probe(pyds, Gst, line_counter: LineCounter, db_writer: VehicleEventWriter):
    """Create a GStreamer buffer probe on nvdsosd sink for line-crossing detection and DB enqueue."""

    def osd_sink_pad_buffer_probe(pad, info, _user_data):
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        if not batch_meta:
            return Gst.PadProbeReturn.OK

        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            except StopIteration:
                break

            l_obj = frame_meta.obj_meta_list
            while l_obj is not None:
                try:
                    obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
                except StopIteration:
                    break

                color = extract_vehicle_color(obj_meta, pyds) or "unknown"
                label = obj_meta.obj_label or f"class_{obj_meta.class_id}"
                rect = obj_meta.rect_params

                event = line_counter.update_track(
                    vehicle_id=int(obj_meta.object_id),
                    left=float(rect.left),
                    top=float(rect.top),
                    width=float(rect.width),
                    height=float(rect.height),
                    frame_num=int(frame_meta.frame_num),
                    vehicle_label=label,
                    vehicle_color=color,
                )
                if event is not None:
                    print(json.dumps(event.to_dict()), flush=True)
                    db_writer.enqueue(event)

                try:
                    l_obj = l_obj.next
                except StopIteration:
                    break

            line_counter.prune_stale_tracks(int(frame_meta.frame_num))
            _attach_line_osd(batch_meta, frame_meta, line_counter, pyds)

            try:
                l_frame = l_frame.next
            except StopIteration:
                break

        return Gst.PadProbeReturn.OK

    return osd_sink_pad_buffer_probe


def _on_uridecodebin_source_setup(_uridecodebin, source_element) -> None:
    """Configure rtspsrc properties when uridecodebin instantiates the RTSP source."""
    factory = source_element.get_factory()
    if factory and factory.get_name() == "rtspsrc":
        source_element.set_property("latency", 200)
        source_element.set_property("drop-on-latency", True)


def _on_uridecodebin_pad_added(_uridecodebin, new_pad, streammux) -> None:
    """Link decoded video stream pad from uridecodebin into nvstreammux sink_0."""
    caps = new_pad.get_current_caps()
    if not caps or caps.get_size() == 0:
        return

    structure = caps.get_structure(0)
    if not structure.get_name().startswith("video/"):
        return

    features = caps.get_features(0)
    if not features.contains("memory:NVMM"):
        sys.stderr.write("Warning: decoded video pad does not use NVMM memory.\n")

    sink_pad = (
        streammux.request_pad_simple("sink_0")
        if hasattr(streammux, "request_pad_simple")
        else streammux.get_request_pad("sink_0")
    )
    if sink_pad and not sink_pad.is_linked():
        new_pad.link(sink_pad)


def build_pipeline(
    args: argparse.Namespace,
    Gst,
    pyds,
    line_counter: LineCounter,
    db_writer: VehicleEventWriter,
):
    """Construct and link the DeepStream GStreamer pipeline."""
    pipeline = Gst.Pipeline.new("vehicle-analytics-phase2")
    if not pipeline:
        raise RuntimeError("Unable to create GStreamer pipeline.")

    source = Gst.ElementFactory.make("uridecodebin", "rtsp-source")
    streammux = Gst.ElementFactory.make("nvstreammux", "stream-muxer")
    pgie = Gst.ElementFactory.make("nvinfer", "primary-vehicle-detector")
    tracker = Gst.ElementFactory.make("nvtracker", "nvdcf-tracker")
    sgie = Gst.ElementFactory.make("nvinfer", "secondary-color-classifier")
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "nvvideo-converter")
    nvosd = Gst.ElementFactory.make("nvdsosd", "onscreen-display")
    sink_name = "fakesink" if args.no_display else "nveglglessink"
    sink = Gst.ElementFactory.make(sink_name, "video-output")

    elements = [source, streammux, pgie, tracker, sgie, nvvidconv, nvosd, sink]
    if any(el is None for el in elements):
        raise RuntimeError(
            "Failed to create one or more DeepStream/GStreamer elements "
            "(uridecodebin, nvstreammux, nvinfer, nvtracker, nvvideoconvert, nvdsosd, sink)."
        )

    source.set_property("uri", args.rtsp_url)
    source.connect("source-setup", _on_uridecodebin_source_setup)
    source.connect("pad-added", _on_uridecodebin_pad_added, streammux)

    streammux.set_property("width", args.width)
    streammux.set_property("height", args.height)
    streammux.set_property("batch-size", 1)
    streammux.set_property("live-source", 1)
    streammux.set_property("batched-push-timeout", 40000)

    pgie.set_property("config-file-path", str(args.pgie_config))

    tracker.set_property("ll-lib-file", args.tracker_lib)
    tracker.set_property("ll-config-file", str(args.tracker_config))
    tracker.set_property("tracker-width", 640)
    tracker.set_property("tracker-height", 384)
    tracker.set_property("gpu-id", 0)

    sgie.set_property("config-file-path", str(args.sgie_config))

    if not args.no_display:
        sink.set_property("sync", False)

    for element in elements:
        pipeline.add(element)

    if not (
        streammux.link(pgie)
        and pgie.link(tracker)
        and tracker.link(sgie)
        and sgie.link(nvvidconv)
        and nvvidconv.link(nvosd)
        and nvosd.link(sink)
    ):
        raise RuntimeError("Failed to link DeepStream pipeline elements.")

    osd_sink_pad = nvosd.get_static_pad("sink")
    if not osd_sink_pad:
        raise RuntimeError("Unable to obtain nvdsosd sink pad.")
    osd_sink_pad.add_probe(
        Gst.PadProbeType.BUFFER,
        make_osd_sink_probe(pyds, Gst, line_counter, db_writer),
        None,
    )

    return pipeline


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    load_dotenv_if_present(args.env_file)

    try:
        GLib, Gst, pyds = import_deepstream_runtime()
        line_counter = validate_runtime_inputs(args)
        db_config = DatabaseConfig.from_env()
        db_writer = VehicleEventWriter(db_config)
        db_writer.start()
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1

    Gst.init(None)

    try:
        pipeline = build_pipeline(args, Gst, pyds, line_counter, db_writer)
    except RuntimeError as exc:
        db_writer.close()
        sys.stderr.write(f"{exc}\n")
        return 1

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_bus_message(_bus, message) -> bool:
        msg_type = message.type
        if msg_type == Gst.MessageType.EOS:
            print("End of stream reached.")
            loop.quit()
        elif msg_type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            sys.stderr.write(f"GStreamer error: {err}\nDebug: {debug}\n")
            loop.quit()
        return True

    bus.connect("message", on_bus_message)

    print(f"Starting DeepStream pipeline for RTSP stream: {args.rtsp_url}")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except KeyboardInterrupt:
        print("Interrupted by user, stopping pipeline.")
    finally:
        pipeline.set_state(Gst.State.NULL)
        db_writer.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
