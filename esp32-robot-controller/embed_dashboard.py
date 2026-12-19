Import('env')
from pathlib import Path
import gzip
folder=Path(env.subst('$BUILD_DIR'))/'generated'
folder.mkdir(parents=True,exist_ok=True)
html=(Path(env.subst('$PROJECT_DIR'))/'dashboard/index.html').read_text()
drive=(Path(env.subst('$PROJECT_DIR'))/'dashboard/drive.js').read_text()
html=html.replace('<!--DRIVE_SCRIPT-->','<script>\n'+drive+'\n</script>')
data=gzip.compress(html.encode(),mtime=0)
(folder/'DashboardHtml.h').write_text('#pragma once\nstatic const unsigned char DASHBOARD_HTML[] PROGMEM = {'+','.join(str(b) for b in data)+'};\n')
env.Append(CPPPATH=[str(folder.resolve())])
