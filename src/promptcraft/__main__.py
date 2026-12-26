import argparse
import json
import sys
from pathlib import Path

from .paths import offline


def main():
    offline()
    parser = argparse.ArgumentParser(prog="python -m promptcraft")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    from .commands import options, dispatch

    options(cmds)
    cmds.add_parser("doctor").add_argument("--gpu", action="store_true")
    app = cmds.add_parser("app")
    app.add_argument("--port", type=int, default=7860)
    infer = cmds.add_parser("infer")
    infer.add_argument("brief", nargs="?", default="")
    infer.add_argument("--scene", choices=["ppt", "ad_video"], default="ppt")
    infer.add_argument("--request", type=Path, help="UTF-8 JSON 请求")
    infer.add_argument("--json", action="store_true")
    infer.add_argument("--choice", type=int, choices=[1, 2])
    infer.add_argument("--skip", action="store_true")
    infer.add_argument("--output", type=Path)
    infer.add_argument("--version", choices=["B1", "B2", "M1", "M2"], default="B1")
    infer.add_argument("--base", choices=["qwen4", "qwen17"], default="qwen4")
    infer.add_argument("--budget", type=int, default=4096)
    infer.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.cmd == "doctor":
        from .doctor import check

        report = check(args.gpu)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return int(not report["ok"])
    if args.cmd == "app":
        from .ui.server import launch

        launch(args.port)
        return 0
    from .generators.runtime import infer as run
    from .core.models import Request, render

    try:
        if args.cmd != "infer":
            return dispatch(args)
        data = (
            json.loads(args.request.read_text(encoding="utf-8-sig"))
            if args.request
            else dict(scene=args.scene, brief=args.brief)
        )
        if args.choice:
            data["choice"] = args.choice
        if args.skip:
            data["skip"] = True
        result, trace = run(Request.model_validate(data), args.version, args.base, args.budget)
        if args.trace:
            args.trace.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf8")
        if args.json:
            body = result.model_dump_json(by_alias=True, indent=2)
        else:
            body = render(result)
            for line in [
                result.status,
                *result.questions,
                *result.choices,
                *result.assumptions,
                *result.notes,
                result.subtitle,
            ]:
                if line:
                    print(line, file=sys.stderr)
        if args.output and body:
            args.output.write_text(body + "\n", encoding="utf-8")
        else:
            print(body)
        return 2 if result.status == "clarify" else 0
    except (ImportError, OSError, ValueError, KeyError, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
