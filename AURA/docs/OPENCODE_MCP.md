# JERRY MCP in OpenCode

OpenCode uses JERRY's existing local stdio MCP bridge. It connects through
`run_aura_mcp.sh` to the running dashboard's private Unix socket. The installed
OpenCode configuration is `~/.config/opencode/opencode.jsonc` under the `jerry`
server name. Restart an open OpenCode session after changing MCP configuration.

For this machine's OpenCode configuration format, the entry is:

```json
"jerry": {
  "type": "local",
  "command": ["/bin/bash", "/home/prashanna/Documents/PROJECT VBMD/run_aura_mcp.sh"],
  "enabled": true,
  "timeout": 330000
}
```

Use `opencode mcp list` to check the connection. JERRY must be running for
camera, depth and memory calls. The MCP server can start when JERRY is offline,
but tool calls then return `aura_offline`.

## Useful tools

| Task | MCP tool |
|---|---|
| Dashboard and model health | `aura_get_status` |
| Latest RGB frame | `aura_get_camera_frame` |
| A short sequence from the live camera stream | `aura_sample_camera_stream` |
| Latest relative inverse depth map | `aura_get_depth_map` |
| Camera face or object identification | `aura_vision_identify_person`, `aura_vision_identify_object` |
| Structured memories | `memory_search_compartment`, `memory_upsert_person`, `memory_upsert_object`, `memory_upsert_scene`, `memory_upsert_knowledge` |
| Conversation and voice controls | `aura_get_recent_interactions`, `aura_send_prompt`, `aura_set_system_state` |
| Physical ESP32 status and movement | `aura_robot_get_status`, `aura_robot_move`, `aura_robot_stop`, `aura_robot_read_sensors`, `aura_robot_set_pwm` |

The camera sampler takes 1–8 snapshots with a 0.05–1 second interval and
returns temporary local image paths and frame IDs. It is bounded so an MCP
call never holds an open video stream. Depth values are relative inverse depth,
not metres.

Physical robot movement requires an explicit current user request. Read status
first, use finite movement commands, and call `aura_robot_stop` when needed.
An HTTP acknowledgement cannot prove that the robot physically moved or
stopped; do not retry uncertain movement automatically.

The tool names retain the `aura_` prefix so existing Codex integrations keep
working; `jerry` is the server name shown in OpenCode.
