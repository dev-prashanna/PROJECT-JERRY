"""PlatformIO release target: a complete ESP32 image and integrity manifest."""
Import('env')

import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def package(source, target, env):
    build = Path(env.subst('$BUILD_DIR'))
    release = build / 'release'
    release.mkdir(parents=True, exist_ok=True)
    images = [(offset, Path(env.subst(str(path))))
              for offset, path in env.get('FLASH_EXTRA_IMAGES', [])]
    images.append((env.subst('$ESP32_APP_OFFSET'), build / 'firmware.bin'))
    merged = release / 'firmware-merged.bin'
    command = [env.subst('$PYTHONEXE'), env.subst('$UPLOADER'),
               '--chip', 'esp32', 'merge_bin', '-o', str(merged),
               '--flash_mode', 'dio', '--flash_freq', '40m', '--flash_size', '4MB']
    for offset, path in images:
        command.extend([str(offset), str(path)])
    subprocess.run(command, check=True)
    records = []
    for offset, path in images:
        destination = release / path.name
        shutil.copyfile(path, destination)
        records.append({'file': destination.name, 'offset': str(offset),
                        'size': destination.stat().st_size,
                        'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()})
    records.append({'file': merged.name, 'offset': '0x0',
                    'size': merged.stat().st_size,
                    'sha256': hashlib.sha256(merged.read_bytes()).hexdigest()})
    manifest = {'board': 'esp32dev', 'chip': 'esp32', 'flash_size': '4MB',
                'flash_mode': 'dio', 'flash_frequency': '40m',
                'images': records}
    (release / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (release / 'SHA256SUMS').write_text(''.join(
        f"{item['sha256']}  {item['file']}\n" for item in records))
    print(f'Flash package ready: {release.resolve()}')


env.AddCustomTarget('release', '$BUILD_DIR/${PROGNAME}.bin', package,
                    title='Package firmware',
                    description='Build a merged flash image and SHA-256 manifest',
                    always_build=True)
