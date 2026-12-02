#!/usr/bin/env bash
# Build Architecture: all .deb
set -euo pipefail

PKG="lml"
# Version from lml_version.py (- -> ~)
SRC_VERSION=$(sed -n 's/^VERSION *= *"\(.*\)"/\1/p' lml_version.py 2>/dev/null || true)
[ -n "$SRC_VERSION" ] || { echo "could not read VERSION from lml_version.py (run this from the project root)" >&2; exit 1; }
VERSION=$(printf '%s' "$SRC_VERSION" | tr '-' '~')
MAINTAINER="nether1082 <gitdev@nether1082.pe.kr>"
ROOT="build/${PKG}_${VERSION}"
DEB="build/${PKG}_${VERSION}_all.deb"

FILES="lml_core.py lml_engine.py lml_config.py lml_dataset_loader.py lml_utils.py lml_version.py lml_persona.md"

# Require source files
for f in $FILES; do
  [ -f "$f" ] || { echo "missing file: $f (run this from the project root)" >&2; exit 1; }
done

rm -rf "$ROOT" "$DEB"
install -d "$ROOT/DEBIAN" "$ROOT/usr/bin"

# Install app files
for f in $FILES; do
  install -Dm644 "$f" "$ROOT/usr/lib/lml/$f"
done

# /usr/bin/lml launcher
cat > "$ROOT/usr/bin/lml" <<'LAUNCHER'
#!/bin/sh
exec "${LML_PYTHON:-python3}" /usr/lib/lml/lml_engine.py "$@"
LAUNCHER
chmod 755 "$ROOT/usr/bin/lml"

SIZE=$(du -sk "$ROOT/usr" | cut -f1)
cat > "$ROOT/DEBIAN/control" <<CONTROL
Package: ${PKG}
Version: ${VERSION}
Section: science
Priority: optional
Architecture: all
Depends: python3 (>= 3.10)
Recommends: python3-venv, python3-pip
Installed-Size: ${SIZE}
Maintainer: ${MAINTAINER}
Description: Let's Make LLM - AI-assisted model training pipeline
 Architecture-independent alpha package (Architecture: all). Requires
 torch, transformers, datasets, accelerate, tokenizers, peft and
 galore-torch in the Python environment that runs it (see LML_PYTHON).
CONTROL

chmod 755 "$ROOT/DEBIAN"
dpkg-deb --build --root-owner-group "$ROOT" "$DEB"
echo
echo "Built: $DEB"
