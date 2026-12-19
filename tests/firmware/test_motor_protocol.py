"""Compile the real motor source against inert Arduino/UDP stubs."""
import ast
import json
from pathlib import Path
import shutil
import subprocess

import pytest


def test_invalid_packets_and_speed_updates_never_refresh_movement_deadline(tmp_path):
    compiler=shutil.which('g++')
    if compiler is None:pytest.skip('g++ unavailable')
    root=Path(__file__).resolve().parents[2]
    tree=ast.parse((root/'audit/reproduce_findings.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='firmware')
    constants={node.targets[0].id:node.value.value for node in function.body
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Constant)}
    (tmp_path/'WiFi.h').write_text(constants['header'])
    (tmp_path/'WiFiUdp.h').write_text(constants['udp_header'])
    source='#include <cassert>\n#include '+json.dumps(str(root/'esp32-motor-driver/src/main.cpp'))+'\n'+r'''
void packet(const char* text,unsigned long advance=0) {
  audit_now+=advance;udp.incoming=text;loop();
}
int main() {
  setup();audit_now=1;packet("F");assert(lastAction=='F');
  unsigned long accepted=lastCommandMs;
  const char* invalid[]={"?","FF","V","V-1","V256","V12x","V9999","Sbad"};
  int initial=motorSpeed;
  for (const char* text:invalid) {packet(text,10);assert(lastCommandMs==accepted);assert(motorSpeed==initial);}
  packet("V150");assert(motorSpeed==150 && lastCommandMs==accepted);
  for (int i=0;i<10;i++) packet("?",1000);
  assert(lastAction=='S');
  packet("F");packet("V100",2001);assert(lastAction=='S');
  packet("B");packet("S",100);assert(lastAction=='S');
}
'''
    (tmp_path/'probe.cpp').write_text(source)
    subprocess.run([compiler,'-std=c++17','-I',str(tmp_path),str(tmp_path/'probe.cpp'),'-o',str(tmp_path/'probe')],
        check=True,capture_output=True,text=True)
    subprocess.run([str(tmp_path/'probe')],check=True,capture_output=True,text=True)
