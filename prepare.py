"""Run the Tencent pipeline. The original Amazon pilot remains separately accessible."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "src"))
    os.chdir(root)
    if sys.argv[1:2] == ["amazon"]:
        from recsys_gr.amazon import main
    else:
        if sys.argv[1:2] == ["tencent"]:
            sys.argv.pop(1)
        from recsys_gr.data.__main__ import main
    main()
