#!/usr/bin/env bash
# Build an Architecture: all .deb from the project root (run: bash build_deb.sh).
# "all" means the package is CPU-architecture independent (amd64, arm64, ...):
# it ships pure Python and a /usr/bin/lml launcher.
set -euo pipefail

PKG="lml"
# Single source of truth is lml_version.py; Debian marks pre-releases with "~".
SRC_VERSION=$(sed -n 's/^VERSION *= *"\(.*\)"/\1/p' lml_version.py 2>/dev/null || true)
[ -n "$SRC_VERSION" ] || { echo "could not read VERSION from lml_version.py (run this from the project root)" >&2; exit 1; }
VERSION=$(printf '%s' "$SRC_VERSION" | tr '-' '~')
MAINTAINER="nether1082 <gitdev@nether1082.pe.kr>"
ROOT="build/${PKG}_${VERSION}"
DEB="build/${PKG}_${VERSION}_all.deb"

FILES="lml_core.py lml_engine.py lml_config.py lml_dataset_loader.py lml_utils.py lml_version.py lml_persona.md"

# Fail early if a source file is missing
for f in $FILES; do
  [ -f "$f" ] || { echo "missing file: $f (run this from the project root)" >&2; exit 1; }
done

rm -rf "$ROOT" "$DEB"
install -d "$ROOT/DEBIAN" "$ROOT/usr/bin"

# Application files (the persona must sit beside lml_engine.py)
for f in $FILES; do
  install -Dm644 "$f" "$ROOT/usr/lib/lml/$f"
done

# Launcher: set LML_PYTHON to use a specific interpreter (e.g. a venv with torch)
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
