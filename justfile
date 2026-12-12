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
bench preset="linux-release":
    cmake --build --preset {{preset}} --target barygrad_bench
    ./out/build/{{preset}}/barygrad_bench --json out/bench-linux-cpu.json

[unix]
profile preset="linux-release":
    cmake --build --preset {{preset}} --target barygrad_bench
    ./out/build/{{preset}}/barygrad_bench --profile

[unix]
bench-check preset="linux-release" baseline="benchmarks/baselines/linux-cpu.json":
    cmake --build --preset {{preset}} --target barygrad_bench
    ./out/build/{{preset}}/barygrad_bench --json out/bench-linux-cpu.json
    python3 tools/bench/ratchet.py check --input out/bench-linux-cpu.json --baseline {{baseline}}

[unix]
bench-ratchet preset="linux-release" baseline="benchmarks/baselines/linux-cpu.json":
    cmake --build --preset {{preset}} --target barygrad_bench
    ./out/build/{{preset}}/barygrad_bench --json out/bench-linux-cpu.json
    python3 tools/bench/ratchet.py ratchet --input out/bench-linux-cpu.json --baseline {{baseline}}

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
bench:
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release --target barygrad_bench
    .\out\build\windows-msvc\Release\barygrad_bench.exe --json out\bench-windows.json

[windows]
profile:
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release --target barygrad_bench
    .\out\build\windows-msvc\Release\barygrad_bench.exe --profile

[windows]
bench-check baseline="benchmarks/baselines/windows.json":
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release --target barygrad_bench
    .\out\build\windows-msvc\Release\barygrad_bench.exe --json out\bench-windows.json
    python tools/bench/ratchet.py check --input out\bench-windows.json --baseline {{baseline}}

[windows]
bench-ratchet baseline="benchmarks/baselines/windows.json":
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release --target barygrad_bench
    .\out\build\windows-msvc\Release\barygrad_bench.exe --json out\bench-windows.json
    python tools/bench/ratchet.py ratchet --input out\bench-windows.json --baseline {{baseline}}

[windows]
gate:
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --preset windows-msvc
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 ctest --preset windows-release --output-on-failure

[unix]
docs-doxygen:
    mkdir -p out/docs/doxygen
    doxygen docs/Doxyfile

[windows]
docs-doxygen:
    New-Item -ItemType Directory -Force -Path out/docs/doxygen | Out-Null
    doxygen docs/Doxyfile

docs: docs-doxygen
    python -m sphinx -b html -c docs docs/ja out/docs/html/ja

[unix]
format:
    find include src tests examples benchmarks -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format -i

[unix]
format-check:
    find include src tests examples benchmarks -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror

[unix]
py-install:
    python3 -m pip install --no-build-isolation --editable ".[dev]"

[unix]
py-test:
    python3 -m pytest tests/python -v

[windows]
py-install:
    powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 python -m pip install --no-build-isolation --editable ".[dev]"

[windows]
py-test:
    python -m pytest tests/python -v
