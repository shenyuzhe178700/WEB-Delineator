"""通用影像到海湾边界的完整流程入口，不读取固定案例或专项名单。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bay_boundary.workflow_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
