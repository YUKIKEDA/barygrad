# ビルドとプロジェクトへの組み込み

## 1. Windows（MSVC + vcpkg + Direct3D 12）

### 前提ツール

- Visual Studio 2022（17.10 以上、C++ デスクトップ開発ワークロード）
- CMake 3.25 以上
- vcpkg（Visual Studio 付属の `VC\vcpkg` または独立した `VCPKG_ROOT`）

### コマンドラインからのビルドとテスト

`tools/dev/msvc.ps1` が `VsDevCmd.bat`・Visual Studio 内蔵の `ninja.exe`・`VCPKG_ROOT` を自動で設定します。

```powershell
# just を使用する場合
PS> just gate

# PowerShell ラッパーを直接呼び出す場合
PS> powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --preset windows-msvc
PS> powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release
PS> powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 ctest --preset windows-release --output-on-failure
```

### VS Code CMake Tools での構成

1. 構成プリセットに **`windows-msvc`**、ビルド・テストプリセットに **`windows-debug`** または **`windows-release`** を選択します。
2. 初回構成時に vcpkg マニフェストモードで `directx-dxc` と `gtest` が自動取得されます。
3. ビルド時に `cmake/CompileShaders.cmake` が `src/shaders/*.hlsl` を `dxc -T cs_6_6 -Fh` でコンパイルし、DXIL バイトコードを C++ ヘッダとして静的ライブラリへ埋め込みます（実行時の `.hlsl` や `dxcompiler.dll` の配布は不要です）。

## 2. Linux（CPU バックエンド）

```bash
$ cmake --preset linux-release
$ cmake --build --preset linux-release
$ ctest --preset linux-release --output-on-failure
```

AddressSanitizer + UndefinedBehaviorSanitizer でメモリ安全性と未定義動作を検証する場合：

```bash
$ cmake --preset linux-sanitize
$ cmake --build --preset linux-sanitize
$ ctest --preset linux-sanitize --output-on-failure
```

## 3. 既存プロジェクトへのリンク

### `cmake --install` 経由

```bash
$ cmake --install out/build/linux-release --prefix /path/to/install
```

利用側の `CMakeLists.txt`：

```cmake
find_package(barygrad CONFIG REQUIRED)

# 有効なバックエンド（CPU + Windows なら D3D12）をまとめてリンク
target_link_libraries(my_app PRIVATE barygrad::barygrad)

# CPU のみ、あるいは D3D12 を明示的に指定することも可能
# target_link_libraries(my_app PRIVATE barygrad::cpu)
# target_link_libraries(my_app PRIVATE barygrad::d3d12)
```

### vcpkg オーバーレイポート経由

リポジトリ同梱の `ports/barygrad` をオーバーレイポートとして指定できます。

```bash
$ vcpkg install barygrad --overlay-ports=./ports
```

Windows で D3D12 バックエンドが不要な場合（CPU のみ）：

```bash
$ vcpkg install barygrad[core] --overlay-ports=./ports
```
