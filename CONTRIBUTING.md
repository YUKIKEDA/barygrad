# Contributing to Barygrad

Barygrad へのコントリビューションを歓迎します。プルリクエストを送る前に以下の手順を確認してください。

## コーディング規約

- C++23 標準（GCC 12.2 / Clang 16 / MSVC 19.40 以上でコンパイル可能なサブセット）を使用します。
- フォーマットはリポジトリルートの `.clang-format` と `.editorconfig` に従います。
- 公開 API は例外を投げず、`barygrad::Result<T>`（`std::expected<T, Error>`）でエラーを返します。
- `barygrad::cpu` ターゲットにはサードパーティ依存を追加しません。

## ローカル検証ゲート

変更後に以下がすべてパスすることを確認してください。

### Linux

```bash
just gate
# または:
cmake --preset linux-release && cmake --build --preset linux-release && ctest --preset linux-release --output-on-failure
cmake --preset linux-sanitize && cmake --build --preset linux-sanitize && ctest --preset linux-sanitize --output-on-failure
```

### Windows (D3D12)

```powershell
just gate
```

## 数値勾配検証

新しい微分可能オペレータを追加・変更する場合は、必ず中央有限差分（`tests/test_gradient_check.cpp` や `tests/test_texture_and_clip.cpp` と同様）による解析勾配の一致テストを追加してください。
