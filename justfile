set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

default:
    @just --list

[unix]
configure preset="linux-release":
    cmake --preset {{preset}}

[unix]
build preset="linux-release":
    cmake --build --preset {{preset}}

[unix]
test preset="linux-release":
    ctest --preset {{preset}} --output-on-failure

[unix]
gate:
    cmake --preset linux-release
    cmake --build --preset linux-release
    ctest --preset linux-release --output-on-failure
    cmake --preset linux-sanitize
    cmake --build --preset linux-sanitize
    ctest --preset linux-sanitize --output-on-failure

[windows]
configure:
    powershell -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 -Command "cmake --preset windows-msvc"

[windows]
build config="Release":
    powershell -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 -Command "cmake --build --preset windows-msvc-{{lowercase(config)}}"

[windows]
test config="Release":
    powershell -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 -Command "ctest --preset windows-msvc-{{lowercase(config)}} --output-on-failure"

[windows]
gate:
    powershell -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 -Command "cmake --preset windows-msvc; cmake --build --preset windows-msvc-release; ctest --preset windows-msvc-release --output-on-failure"

[unix]
format:
    find include src tests examples -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format -i

[unix]
format-check:
    find include src tests examples -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
