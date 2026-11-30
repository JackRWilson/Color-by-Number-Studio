"""python build_viewer.py template.png   (run extract_numbers.py first) -> template_viewer.html"""
import sys, json, base64
from pathlib import Path
template = Path(sys.argv[1]); stem = template.stem
b64 = lambda p: base64.b64encode(Path(p).read_bytes()).decode()
data = json.loads(template.with_name(stem + "_data.json").read_text())
html = open(Path(__file__).with_name("viewer_template.html")).read()
html = (html.replace("__IMG__", b64(template)).replace("__IDS__", b64(template.with_name(stem + "_regionids.png")))
            .replace("__DATA__", json.dumps(data)).replace("__KEY__", stem))
out = template.with_name(stem + "_viewer.html"); out.write_text(html); print("wrote", out)
