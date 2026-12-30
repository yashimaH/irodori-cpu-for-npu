# ビルド手順とパフォーマンス計測状況

Lemonade については、日本語 Windows 向けのビルド手順に1点追加が必要です。

## 検証結果

Ryzen AI 9 HX 370 実機、Visual Studio 2026、MSVC 19.52、Release x64 でクリーンビルドしました。

| 検証項目 | 結果 |
|---|---|
| .deps と FastFlowLM の自動検出 | ✅ |
| 空ディレクトリから setup_deps.ps1 で SDK 再構築 | ✅ |
| セットアップの再実行・冪等性 | ✅ |
| Boost なしの NPU 版全19ターゲット | ✅ |
| CPU 専用版全19ターゲット | ✅ |
| kernels-check / signature-check | ✅ |
| stage-profile 実機実行 | ✅ |
| worker-check.py / serve-check.py | ✅ |
| Lemonade 本体・CLI・契約テストのビルド | ✅ |
| Lemonade 契約テスト | ✅ 2/2 |

コンパイラの実際の読み込み記録とリンク記録も確認しました。std::any が使用され、irodori-cpu、Lemonade ともに Boost への参照はありません。

NPU テストは実機で24回実行され、SNR は 40.098～40.197 dB でした。C:\LLM\models\irodori-gguf の PDD2 と fast-24k による音声合成も成功し、SDK 移行前後の音声はバイト単位で一致しました。

## 修正を推奨する点

### 1. Lemonade のビルド手順

日本語 Windows では、CMake 構成時に cpp-httplib の split.py が CP932 のデコードエラーで失敗します。

README の 6.4 節で、CMake 構成前に以下を設定してください。


$env:PYTHONUTF8 = "1"
$env:CL = "/utf-8"

cmake --preset vs18 `
  -S ./Backend/lemonade `
  "-DOPENSSL_ROOT_DIR=$((Resolve-Path ./Backend/.deps/openssl-root).Path)"

この設定でビルドと契約テストの両方が通りました。

## 補足

- Lemonade の契約テストは、一時ディレクトリ名に {} が含まれるサンドボックス環境で失敗しました。通常の Windows 環境では全件合格しています。
- CPU 専用版の /MD と NPU 版の /MT では CPU 合成結果に微差があります。従来からの挙動で、ランタイムをそろえると一致します。
- FastFlowLM 本体のソースビルド用 -IncludeBoost は今回の検証対象外です。

現状の .deps 集約構成を維持して問題ありません。 今回は検証のみ行い、ソースコード、既存 SDK、Lemonade の配備済みバイナリは変更していません。

