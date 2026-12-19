# Physical JERRY exploration through Codex

The JERRY GUI uses Codex for spoken turns. An explicit request such as “Explore
with JERRY for a short time” lets that turn use the `aura_explore_*` MCP tools
through the already registered `aura` server. Opening the GUI no longer starts
OpenCode or physical movement.

The Codex sequence is `aura_explore_start` → `aura_explore_inspect` →
`aura_explore_move` → inspect again, ending with `aura_explore_stop`. Each
inspection verifies the safety firmware, motor guard and front IR, then reads
ESP32 distances and fault flags, a fresh camera image, and a fresh 3×4 relative
depth grid. A missing or stale input
blocks movement. The returned inspection ID is valid for one movement attempt
and expires after three seconds. Codex chooses a direction; the tool rejects
forward and reverse moves with inadequate sonar clearance.

Each move fixes both motor channels at PWM 60, requests a 350 ms lease from
the ESP32, and then sends STOP. A session lasts at most 60 seconds or 20 move
attempts. It cannot continue after a failed or uncertain move. The ESP32's
own obstacle interlocks remain active. HTTP acknowledgements do not verify
wheel motion or stopping; depth scores are relative, not metres.

Start the dashboard with `./run_phone_jerry.sh`. Codex must have the `aura`
MCP registration from `config/aura/codex-mcp.toml` (already installed on this
machine). A fresh Codex process loads the new tools. The old OpenCode manual
scripts remain for historical use; do not run them alongside Codex exploration
or another physical controller.

This change was tested with a fake board and an MCP stdio protocol check. It
has not been run against the physical robot.
