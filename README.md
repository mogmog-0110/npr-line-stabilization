# npr-line-stabilization

3D から自動生成したトゥーン輪郭線は、動かすとフレームごとにちらつく。そこで、モーションベクタを使って前フレームを再投影・合成する TAA の考え方を、色ではなく輪郭線に適用した。ちらつきを抑える。自作エンジン MitiruEngine に一式を実装した。

作ったもの。

- G-buffer への motion vector / objectId チャネルの追加と、前フレームの保持
- 深度の段差と法線の折れを使った screen-space 輪郭抽出
- 再投影と履歴検証による時間安定化。EMA 方式と、線の芯を残す dropout-filling 方式の 2 種類
- 変形メッシュの per-vertex velocity、glTF / VRM 読み込み、線幅などを調整するスタイライズ後処理

フレーム間の再投影残差を 63%、線幅ジッタを 67% 削減した。各段階の数値は `harness/` の自動テストで固定している。効果を数値で確認できる。

`demo/windy_cloth` は、Verlet 質点ばねの布に突風を当てるリアルタイムデモである。布のシワは背面法では描けず、テクスチャにも事前に描けないため、screen-space 検出を使う。安定化の有無を並べて表示する。

解説と多視点ビューア: https://mogmog-0110.github.io/npr-lines.html

## ライセンス

MIT。詳細は [LICENSE](LICENSE)。
