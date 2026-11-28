"""Core smoke test: read one prediction-hypothesis session read-only, write a small summary to runs/core-smoke/.
Usage: python scripts/smoke_core.py [session] [--survey]"""
import json
import sys

from core import RunLogger, data_root, runs_root
from core.data import Session, list_sessions
from core.disk import free_gb


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "1120_02052024_2rooms"
    lg = RunLogger("core-smoke", run_id=name, root=runs_root(), config={"session": name}, seed=0)
    info = Session(name).info().to_dict()
    lg.log(f"free GB on output fs: {free_gb(lg.dir):.1f}")
    lg.summary(**info)
    if "--survey" in sys.argv:
        rows = [Session(n).info().to_dict() for n in list_sessions()]
        lg.path("survey.json").write_text(json.dumps(rows))
    print(json.dumps(info, indent=2))
    print("written to", lg.dir)


if __name__ == "__main__":
    main()
