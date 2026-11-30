"""노트북의 %%writefile 셀을 .py 파일로 꺼낸다.

사용법: python tools/extract_code.py <노트북> <출력 폴더>
"""
import json
import re
import sys
from pathlib import Path

WRITEFILE = re.compile(r"\s*%%writefile\s+(?:-a\s+)?(\S+)[^\n]*\n")


def main(argv):
    if len(argv) != 3:
        sys.exit(__doc__)
    nb, out = Path(argv[1]), Path(argv[2])
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for cell in cells:
        src = "".join(cell["source"])
        m = WRITEFILE.match(src)
        if cell["cell_type"] != "code" or not m:
            continue
        name = Path(m.group(1)).name
        (out / name).write_text(src[m.end():].rstrip() + "\n", encoding="utf-8")
        print("추출:", name)
        count += 1
    if count == 0:
        print("%%writefile 셀이 없습니다:", nb)


if __name__ == "__main__":
    main(sys.argv)
