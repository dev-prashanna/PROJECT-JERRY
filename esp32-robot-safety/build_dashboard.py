"""Build a deterministic gzip header for the ESP32 dashboard."""

from pathlib import Path
import gzip


if "Import" in globals():
    Import("env")
    ROOT = Path(env.subst("$PROJECT_DIR"))
else:
    ROOT = Path(__file__).resolve().parent
source = (ROOT / "src/Dashboard.h").read_text()
html = source.split('R"HTML(', 1)[1].split(')HTML";', 1)[0].encode()
compressed = gzip.compress(html, compresslevel=9, mtime=0)
values = ",\n  ".join(
    ",".join(f"0x{byte:02x}" for byte in compressed[index:index + 16])
    for index in range(0, len(compressed), 16)
)
(ROOT / "src/DashboardGzip.h").write_text(
    "#pragma once\n#include <Arduino.h>\n"
    "static const uint8_t DASHBOARD_GZIP[] PROGMEM = {\n  " + values + "\n};\n"
)
print(f"Dashboard: {len(html)} bytes HTML, {len(compressed)} bytes gzip")
