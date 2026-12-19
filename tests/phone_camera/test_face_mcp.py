"""Exercise the real MCP handshake/tool schemas over stdio, without a phone."""
import unittest
from pathlib import Path


class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_handshake_tools_and_validation(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        root=Path(__file__).resolve().parents[2]
        parameters=StdioServerParameters(command='/bin/bash',args=[str(root/'run_phone_face_mcp.sh')])
        async with stdio_client(parameters) as (reader,writer):
            async with ClientSession(reader,writer) as client:
                await client.initialize()
                listing=await client.list_tools()
                self.assertEqual({tool.name for tool in listing.tools},
                    {'speak','set_expression','gesture','stop_speaking','get_status','reset_face'})
                bad=await client.call_tool('speak',{'text':'Hello','emotion':'invalid'})
                self.assertTrue(bad.isError)
                # Empty speech must reject rather than enqueue model work.
                empty=await client.call_tool('speak',{'text':''})
                self.assertTrue(empty.isError)
                status=await client.call_tool('get_status',{})
                self.assertFalse(status.isError)
                import json
                payload = status.structuredContent or json.loads(status.content[0].text)
                self.assertEqual(payload['jobs'],[])
