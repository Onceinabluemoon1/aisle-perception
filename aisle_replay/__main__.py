"""replay、velocity、prove-kill、train、measure、dump-clips"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from aisle_replay.replay import run_replay_cli
from aisle_replay.velocity_node import serve
from PIL import Image
from aisle_replay.clips import build_clip
from aisle_replay.prove_kill import main as prove_main

def add_perception_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--detector", default="fixture", choices=["fixture", "yolo", "sam3"])
    p.add_argument("--weights", default=None)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--depth", default="sensor", choices=["sensor", "da3"])
    p.add_argument("--depth-model-id", default="depth-anything/DA3METRIC-LARGE")
    p.add_argument("--depth-device", default=None, help="cuda、mps 或 cpu，不填就自动选")
    p.add_argument("--fuse", default="sensor", choices=["sensor", "min"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aisle_replay")
    sub = parser.add_subparsers(dest="cmd", required=True)
  
    replay = sub.add_parser("replay", help="replay一段RGB-D")
    replay.add_argument("--clip", required=True, choices=["empty", "person", "tote", "pallet", "tote_1m"])
    add_perception_args(replay)
    replay.add_argument("--events", default=None)
    replay.add_argument("--ready", default=None)
    replay.add_argument("--release", default=None)
    replay.add_argument("--frame-sleep-ms", type=int, default=0)
  
    velocity = sub.add_parser("velocity", help="速度占位进程")
    velocity.add_argument("--host", default="127.0.0.1")
    velocity.add_argument("--port", type=int, required=True)
    velocity.add_argument("--vx", type=float, default=0.8)
    sub.add_parser("prove-kill", help="kill速度进程后人回放仍STOP_PERSON")
    inject = sub.add_parser("inject", help="对一个感知组合跑故障注入表")
    add_perception_args(inject)
    inject.add_argument("--json", default=None)
    train = sub.add_parser("train", help="在合成帧上微调YOLO11-seg")
    train.add_argument("--epochs", type=int, default=40)
    train.add_argument("--out", default=None)
    measure = sub.add_parser("measure", help="测量召回、距离误差、前向毫秒")
    measure.add_argument("--weights", default=None)
    dump = sub.add_parser("dump-clips", help="把四段回放写成png，便于看画面")
    dump.add_argument("--dir", required=True)
    args = parser.parse_args(argv)
  
    if args.cmd == "replay":
        return run_replay_cli(args)
    if args.cmd == "velocity":
        serve(args.host, args.port, args.vx)
        return 0
    if args.cmd == "inject":
        from aisle_replay.faults import main as inject_main
        from aisle_replay.replay import load_stack

        return inject_main(load_stack(args), args.json)
    if args.cmd == "prove-kill":
        return prove_main()
    if args.cmd == "train":
        from aisle_replay.train_synth import train as train_model

        out = train_model(epochs=args.epochs, out=Path(args.out) if args.out else None)
        print(out)
        return 0
    if args.cmd == "measure":
        from aisle_replay.measure import main as measure_main

        return measure_main(args.weights)
    if args.cmd == "dump-clips":
        dest = Path(args.dir)
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("empty", "person", "tote", "pallet", "tote_1m"):
            clip = build_clip(name)
            for event_i, frame in enumerate(clip.frames):
                path = dest / f"{name}_{event_i:02d}_{clip.expected_reasons[event_i]}.png"
                Image.fromarray(frame.rgb, mode="RGB").save(path)
                print(path, int((frame.label > 0).sum()))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
