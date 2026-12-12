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
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --preset windows-msvc

[windows]
build config="release":
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-{{config}}

[windows]
test config="release":
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 ctest --preset windows-{{config}} --output-on-failure

[windows]
gate:
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --preset windows-msvc
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 ctest --preset windows-release --output-on-failure

docs-doxygen:
    New-Item -ItemType Directory -Force -Path out/docs/doxygen | Out-Null
    doxygen docs/Doxyfile

docs: docs-doxygen
    python -m sphinx -b html -c docs docs/ja out/docs/html/ja

[unix]
format:
    find include src tests examples -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format -i

[unix]
format-check:
    find include src tests examples -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
