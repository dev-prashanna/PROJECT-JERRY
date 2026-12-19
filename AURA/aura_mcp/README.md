# AURA local control bridge

The dashboard starts a private Unix socket at `~/.cache/aura/mcp.sock` (directory mode `700`, socket mode `600`). `AURA_MCP_SOCKET` overrides the path for tests or a separate instance. The socket is local only; there is no HTTP listener or cloud transport.

One JSON object is sent per connection, followed by a newline:

```json
{"method":"get_camera_frame","params":{"save_image":true}}
```

The bridge returns one JSON line with either `{"ok":true,"result":{...}}` or `{"ok":false,"error":{"code":"camera_unavailable","message":"..."}}`. Requests are limited to 4 MiB. The server runs in a daemon thread; it reads AURA's synchronized buffers, calls agent APIs, and submits prompts to the existing pipeline scheduler. It never updates Qt widgets. The GUI starts and stops the bridge with its event loop.

`aura_get_camera_frame` and `aura_get_depth_map` return temporary PNG paths and metadata. Depth values are relative inverse depth, so the center/min/max fields are **not meters**. `aura_get_sensor_readings` exposes AURA system status; robot telemetry is available through `aura_robot_read_sensors` and `aura_robot_watch_sensors`.

The AURA MCP exposes `aura_robot_read_sensors`, `aura_robot_read_distances`, `aura_robot_watch_sensors`, `aura_robot_set_pwm`, `aura_robot_move`, `aura_robot_stop`, and `aura_robot_get_status`. The board address comes from `VBMD_ROBOT_URL` or `robot_url.txt`. The current ESP32 firmware enforces a local motion lease and front IR obstacle stop; HTTP acknowledgements still do not verify physical wheel movement. Authorize physical movement explicitly and do not retry an uncertain move automatically.

Persistent facts use AURA's SQLite `declarative_memory` table. Fact metadata and tags live in the small `aura_mcp_metadata` table in the same database. `kind=episode` uses AURA's durable conversation event log; `kind=directive` stores a fact and injects its value into future generated replies. Updates supersede facts or replace events with a new ID. `memory_clear` clears only session turns and a pending pinned context. `memory_pin_context` supplies one subsequent generated reply; it does not alter the persona. Semantic search delegates to AURA's configured memory retriever and may offer only lexical ranking if semantic indexing is disabled.

CLI examples:

```bash
./aura-ctl status
./aura-ctl camera
./aura-ctl depth --no-image
./aura-ctl prompt 'What do you see?' --timeout-s 120
./aura-ctl memory add --subject robot --predicate color --value blue --tag design
./aura-ctl memory add --subject AURA --predicate instruction --value 'Keep replies concise' --kind directive
./aura-ctl memory list --limit 20
./aura-ctl memory update --memory-id fact_... --value red
./aura-ctl memory delete --memory-id fact_...
./aura-ctl memory pin-context 'Mention the current prototype.'
```

Add [the registration block](../../config/aura/codex-mcp.toml) to `~/.codex/config.toml`. Codex must restart to load a new MCP server. The wrapper uses the same `.venv-jerry` environment as the robot MCP server. Run tests with `PYTHONPATH=AURA .venv-jerry/bin/python -m pytest AURA/tests/aura_mcp -q` from the project root.
