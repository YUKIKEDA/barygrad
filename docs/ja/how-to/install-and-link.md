# ビルドとリンク

## CMake プリセットでのビルド

### Windows (MSVC + vcpkg + Direct3D 12)

Visual Studio 2022（MSVC 19.40 以上）と vcpkg を使用します。

```powershell
PS> just gate
```

`just` を使わない場合は、`tools/dev/msvc.ps1` を経由して開発者環境（`cl.exe`, `ninja.exe`, `VCPKG_ROOT`）を初期化した状態で実行します。

```powershell
PS> powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --preset windows-msvc
PS> powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release
PS> powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 ctest --preset windows-release --output-on-failure
```

### Linux (CPU バックエンド)

```bash
$ cmake --preset linux-release
$ cmake --build --preset linux-release
$ ctest --preset linux-release --output-on-failure
```

## 既存プロジェクトへのリンク

`cmake --install` または vcpkg オーバーレイポートで導入後、`find_package(barygrad CONFIG REQUIRED)` でリンクします。

```cmake
find_package(barygrad CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE barygrad::barygrad)
```

CPU のみが必要な場合は `barygrad::cpu`、Windows D3D12 バックエンドを明示的に使う場合は `barygrad::d3d12` をリンクできます。
