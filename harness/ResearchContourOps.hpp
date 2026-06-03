#pragma once

/// @file ResearchContourOps.hpp
/// @brief 研究プロトタイプ: 輪郭線の dropout-filling 安定化（EMA ブレンドの代替）
/// @details EMA ブレンド (`TemporalContourStabilizer`) は幅 1px の線を bilinear 再サンプル
///          で必然的にぼかす（パイロット/実モデル比較で「無対策が一番綺麗」の主因）。
///          本演算子は raw を一切変更せず、**瞬間的な欠落（dropout）だけ**を履歴で補填する:
///            - raw がくっきり出ている画素 → そのまま（シャープさは raw と同一）
///            - raw が弱い画素で、(a) reproject 先の履歴に線があり (b) 近傍に raw の線が
///              生きている → 減衰付きで補填（チラつき＝瞬間欠落を埋める）
///            - 補填値は減衰するため、本当に消えた線は数フレームでフェードアウト（ghost 防止）
///          検証で有効ならエンジン本体へ昇格させる。

#include <algorithm>
#include <cmath>
#include <vector>

#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/GBuffer.hpp>

namespace research
{

struct DropoutFillParams
{
	float fillThreshold = 0.3f;    ///< raw がこれ未満の画素のみ補填対象（線の芯は触らない）
	float histThreshold = 0.35f;   ///< reproject 履歴がこれ以上 =「前フレームここに線があった」
	float supportThreshold = 0.3f; ///< 3x3 近傍 raw の最大がこれ以上 = 線が近くに生きている
	float decay = 0.75f;           ///< 補填値の減衰。消えた線は decay^n でフェードアウト
	bool useObjId = true;          ///< objectId gate（別物体の履歴を混ぜない）
};

/// @brief クランプ付き bilinear サンプル。
[[nodiscard]] inline float dfBilinear(const std::vector<float>& f, int w, int h,
                                      float fx, float fy) noexcept
{
	using mitiru::render::clampCoord;
	const int x0 = clampCoord(static_cast<int>(std::floor(fx)), w);
	const int y0 = clampCoord(static_cast<int>(std::floor(fy)), h);
	const int x1 = clampCoord(x0 + 1, w), y1 = clampCoord(y0 + 1, h);
	const float tx = fx - std::floor(fx), ty = fy - std::floor(fy);
	const float a = f[static_cast<std::size_t>(y0 * w + x0)];
	const float b = f[static_cast<std::size_t>(y0 * w + x1)];
	const float c = f[static_cast<std::size_t>(y1 * w + x0)];
	const float d = f[static_cast<std::size_t>(y1 * w + x1)];
	return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

/// @brief 3x3 近傍の raw 最大値。
[[nodiscard]] inline float dfNeighborMax(const std::vector<float>& raw, int w, int h,
                                         int x, int y) noexcept
{
	using mitiru::render::clampCoord;
	float best = 0.0f;
	for (int dy = -1; dy <= 1; ++dy)
	{
		for (int dx = -1; dx <= 1; ++dx)
		{
			best = std::max(best, raw[static_cast<std::size_t>(
				clampCoord(y + dy, h) * w + clampCoord(x + dx, w))]);
		}
	}
	return best;
}

/// @brief 輪郭の薄線化: 深度段差の「手前側」のピクセルだけ残す（2px→1px）。
/// @details `detectContours` は 4 近傍比較のため段差の両側（物体側+背景側）をマークし、
///          線が素で 2px 太になる。奥側（自分の depth が近傍最小より深い）を消して
///          手前＝物体側の 1px 線にする。法線折れ（同深度）はそのまま。
[[nodiscard]] inline std::vector<float> frontSideThin(
	const mitiru::render::GBuffer& g, std::vector<float> c, float depthEps = 0.01f)
{
	using mitiru::render::clampCoord;
	const int w = g.width(), h = g.height();
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			const std::size_t i = static_cast<std::size_t>(y * w + x);
			if (c[i] <= 0.0f) { continue; }
			const float own = g.readPixel(x, y).depth;
			float minN = own;
			constexpr int kDx[4] = {-1, 1, 0, 0};
			constexpr int kDy[4] = {0, 0, -1, 1};
			for (int k = 0; k < 4; ++k)
			{
				minN = std::min(minN, g.readPixel(
					clampCoord(x + kDx[k], w), clampCoord(y + kDy[k], h)).depth);
			}
			if (own > minN + depthEps) { c[i] = 0.0f; } // 奥側 → 消す
		}
	}
	return c;
}

/// @brief dropout-filling 安定化。raw は不変、瞬間欠落のみ履歴で補填する。
/// @param cur        現フレーム GBuffer（velocity / objectId）
/// @param prev       前フレーム GBuffer（objectId）
/// @param raw        現フレームの生輪郭
/// @param prevStable 前フレームの本関数出力（初回は空）
[[nodiscard]] inline std::vector<float> dropoutFill(
	const mitiru::render::GBuffer& cur, const mitiru::render::GBuffer& prev,
	const std::vector<float>& raw, const std::vector<float>& prevStable,
	const DropoutFillParams& p = {})
{
	using mitiru::render::clampCoord;
	std::vector<float> out = raw;
	const int w = cur.width(), h = cur.height();
	if (prevStable.empty() || w < 1 || h < 1) { return out; }

	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			const std::size_t i = static_cast<std::size_t>(y * w + x);
			if (raw[i] >= p.fillThreshold) { continue; } // 線の芯はそのまま（ぼかさない）

			const auto& c = cur.readPixel(x, y);
			const float sx = static_cast<float>(x) - c.velocity.x;
			const float sy = static_cast<float>(y) - c.velocity.y;
			if (sx < 0 || sx > w - 1 || sy < 0 || sy > h - 1) { continue; }
			if (p.useObjId)
			{
				const int ix = clampCoord(static_cast<int>(std::lround(sx)), w);
				const int iy = clampCoord(static_cast<int>(std::lround(sy)), h);
				if (prev.readPixel(ix, iy).objectId != c.objectId) { continue; }
			}

			const float hist = dfBilinear(prevStable, w, h, sx, sy);
			if (hist < p.histThreshold) { continue; }                       // 前に線が無い
			if (dfNeighborMax(raw, w, h, x, y) < p.supportThreshold) { continue; } // 線が死んだ

			out[i] = std::max(raw[i], hist * p.decay); // 瞬間欠落を減衰付きで補填
		}
	}
	return out;
}

} // namespace research
