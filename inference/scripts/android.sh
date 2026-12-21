#!/usr/bin/env bash
# The engine for Android (aarch64-linux-android, API 31): the one way it is
# checked and built.
#
#   scripts/android.sh check            cargo check of the binaries Android ships
#   scripts/android.sh build OUT_DIR    the stripped release engine at
#                                       OUT_DIR/magnitude-engine, with
#                                       OUT_DIR/magnitude-engine.sha256 beside it
#
# Needs the Android NDK (r26 or later), found by ANDROID_NDK_HOME or
# ANDROID_NDK_ROOT, and `rustup target add aarch64-linux-android`. Honours
# CARGO_TARGET_DIR.
#
# C++ in native build scripts (glslang, SPIRV-Tools) links the NDK's static
# libc++ (`c++_static`), whose C++ ABI runtime is a library of its own in the
# NDK (`-lc++abi`), so nothing is left for the app to ship beside the binary.
set -euo pipefail

TARGET=aarch64-linux-android
API=31
# The binaries Android ships: the engine, which an app runs as a process.
PACKAGES=(-p magnitude-engine-cli)

usage() {
	sed -n '2,8p' "$0" >&2
	exit 2
}

mode=${1:-}
case "$mode" in
check) [ $# -eq 1 ] || usage ;;
build) [ $# -eq 2 ] || usage ;;
*) usage ;;
esac

ndk=${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}
if [ -z "$ndk" ] || [ ! -d "$ndk/toolchains/llvm/prebuilt" ]; then
	echo "android.sh: set ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) to an Android NDK" >&2
	exit 1
fi
case "$(uname -s)" in
Linux) host=linux-x86_64 ;;
# The NDK's macOS toolchain is one universal build under this name.
Darwin) host=darwin-x86_64 ;;
*)
	echo "android.sh: the NDK has no toolchain for $(uname -s)" >&2
	exit 1
	;;
esac
bin=$ndk/toolchains/llvm/prebuilt/$host/bin
clang=$bin/$TARGET$API-clang
[ -x "$clang" ] || {
	echo "android.sh: $clang is missing: the NDK lacks API $API" >&2
	exit 1
}

export CC_aarch64_linux_android=$clang
export CXX_aarch64_linux_android=$clang++
export AR_aarch64_linux_android=$bin/llvm-ar
export CXXSTDLIB_aarch64_linux_android=c++_static
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$clang
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-lc++abi"
# Either would replace the target's flags above.
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

cd "$(dirname "$0")/.."
if [ "$mode" = check ]; then
	exec cargo check --locked --target "$TARGET" "${PACKAGES[@]}"
fi

out=$2
cargo build --locked --release --target "$TARGET" "${PACKAGES[@]}"
target_dir=${CARGO_TARGET_DIR:-target}
mkdir -p "$out"
"$bin/llvm-strip" -o "$out/magnitude-engine" "$target_dir/$TARGET/release/magnitude-engine"
(
	cd "$out"
	if command -v sha256sum >/dev/null; then
		sha256sum magnitude-engine
	else
		shasum -a 256 magnitude-engine
	fi >magnitude-engine.sha256
)
echo "$out/magnitude-engine: $(wc -c <"$out/magnitude-engine" | tr -d ' ') bytes, sha256 $(cut -d' ' -f1 "$out/magnitude-engine.sha256")"
