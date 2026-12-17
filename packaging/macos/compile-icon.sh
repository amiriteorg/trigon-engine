#!/usr/bin/env bash
# Produce the layered macOS icon in a package staging directory.
set -euo pipefail
out="${1:?pass an output directory}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$out"
major=$(xcodebuild -version | awk '$1 == "Xcode" {split($2, v, "."); print v[1]}')
if [[ ! "$major" =~ ^[0-9]+$ ]]; then
  echo "Cannot determine Xcode version" >&2
  exit 1
fi
if (( major >= 26 )); then
  xcrun actool "$root/assets/icons/app/macos/source/SolidCraft.icon" \
    --compile "$out" --platform macosx --minimum-deployment-target 11.0 \
    --app-icon SolidCraft --output-partial-info-plist "$out/icon-info.plist" \
    --output-format human-readable-text
else
  # The macOS 14 release runner predates Icon Composer. Verify the original export.
  curl --fail --silent --show-error --location \
    https://raw.githubusercontent.com/tangency-labs/solidcraft/0f880431ec9372c3e9854daa4645a6ec86461bdc/assets/icons/app/macos/exports/Assets.car \
    --output "$out/Assets.car"
  (cd "$out" && echo 'e0c34d67cfd67ba5959f67c68ea00a4b2b611dc608aa3db91a301c232f007db9  Assets.car' | shasum -a 256 -c -)
fi
test -s "$out/Assets.car"
