# npr-line-stabilization

3D から自動生成したトゥーン輪郭線は、動かすとフレームごとにチラつく。TAA と同じ考え方
（モーションベクタで前フレームを再投影して合成する）を、色ではなく輪郭線に当てて
安定させる実験。自作エンジン MitiruEngine の上に一式を実装した。

作ったもの。

- G-buffer への motion vector / objectId チャネルと前フレーム保持
- 深度段差と法線の折れによる screen-space 輪郭抽出
- 再投影と履歴検証による時間安定化。EMA 方式と、線の芯を残す dropout-filling 方式の 2 種
- 変形メッシュの per-vertex velocity、glTF / VRM 読み込み、線幅などのスタイライズ後処理

フレーム間の再投影残差で 63% 減、線幅ジッタで 67% 減。各段階の数値は `harness/` の
自動テストで固定してある。

`demo/windy_cloth` は Verlet 質点ばねの布に突風を当てるリアルタイムデモ。布のシワは
背面法では描けずテクスチャにも事前に描けないので、screen-space 検出の出番になる。
安定化の有無を並べて表示する。

解説と多視点ビューア: https://mogmog-0110.github.io/npr-lines.html

## ライセンス

MIT。詳細は [LICENSE](LICENSE)。
