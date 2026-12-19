#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
SDK="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-$HOME/Android/Sdk}}"
BT="$SDK/build-tools/35.0.0"
PLATFORM="$SDK/platforms/android-35/android.jar"
mkdir -p build/classes build/dex dist
"$BT/aapt2" link -o build/base.apk --manifest AndroidManifest.xml -I "$PLATFORM"
javac --release 8 -classpath "$PLATFORM" -d build/classes src/org/jerry/phonecamera/*.java
jar cf build/classes.jar -C build/classes .
"$BT/d8" --min-api 23 --lib "$PLATFORM" --output build/dex build/classes.jar
python3 - <<'PY'
import zipfile
with zipfile.ZipFile('build/base.apk') as src, zipfile.ZipFile('build/unsigned.apk', 'w') as dst:
    for info in src.infolist():
        dst.writestr(info, src.read(info.filename))
    dst.write('build/dex/classes.dex', 'classes.dex')
PY
if [ ! -f build/local-signing.p12 ]; then
    keytool -genkeypair -keystore build/local-signing.p12 -storepass android -keypass android -alias jerry -keyalg RSA -keysize 2048 -validity 10000 -dname 'CN=Jerry Phone Camera Local Build' -noprompt
fi
"$BT/zipalign" -f 4 build/unsigned.apk build/aligned.apk
"$BT/apksigner" sign --ks build/local-signing.p12 --ks-key-alias jerry --ks-pass pass:android --out dist/jerry-phone-camera.apk build/aligned.apk
"$BT/apksigner" verify --verbose dist/jerry-phone-camera.apk
