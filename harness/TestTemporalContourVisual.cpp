/// @file TestTemporalContourVisual.cpp
/// @brief NPR 輪郭線 時間安定化の定性図 (before/after) を PNG 出力する
/// @details flicker は時間現象なので静止画では見えない。代わりに flicker ヒートマップ
///          |C_t - reproject(C_{t-1})| を baseline(raw) と stabilized で並べ、TCF −63% を
///          視認できる 4 パネル比較図を evidence/ に書き出す（visual-grounding ルール整合）。
///          出力後は Read tool で目視確認すること（definition-of-done）。

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <sgc/math/Vec2.hpp>
#include <sgc/math/Vec3.hpp>

#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/GBuffer.hpp>
#include <mitiru/render/TemporalContour.hpp>
#include <mitiru/util/ImageWriter.hpp>

using namespace mitiru::render;

namespace
{
constexpr int W = 320, H = 180;

void fillBackground(GBuffer& g)
{
	GBufferPixel bg;
	bg.depth = 1.0f;
	bg.normal = sgc::Vec3f{0.0f, 0.0f, -1.0f};
	bg.objectId = 0;
	for (int y = 0; y < g.height(); ++y)
	{
		for (int x = 0; x < g.width(); ++x) { g.writePixel(x, y, bg); }
	}
}

void rasterizeDisc(GBuffer& g, float cx, float cy, float r, sgc::Vec2f vel)
{
	const float r2 = r * r;
	for (int y = 0; y < g.height(); ++y)
	{
		for (int x = 0; x < g.width(); ++x)
		{
			const float dx = static_cast<float>(x) - cx;
			const float dy = static_cast<float>(y) - cy;
			if (dx * dx + dy * dy > r2) { continue; }
			GBufferPixel px;
			px.depth = 0.5f;
			px.normal = sgc::Vec3f{0.0f, 0.0f, -1.0f};
			px.objectId = 1;
			px.velocity = vel;
			g.writePixel(x, y, px);
		}
	}
}

[[nodiscard]] float bilinear(const std::vector<float>& f, float fx, float fy) noexcept
{
	const int x0 = clampCoord(static_cast<int>(std::floor(fx)), W);
	const int y0 = clampCoord(static_cast<int>(std::floor(fy)), H);
	const int x1 = clampCoord(x0 + 1, W), y1 = clampCoord(y0 + 1, H);
	const float tx = fx - std::floor(fx), ty = fy - std::floor(fy);
	const float a = f[static_cast<std::size_t>(y0 * W + x0)];
	const float b = f[static_cast<std::size_t>(y0 * W + x1)];
	const float c = f[static_cast<std::size_t>(y1 * W + x0)];
	const float d = f[static_cast<std::size_t>(y1 * W + x1)];
	return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

/// @brief flicker マップ |sig_t(p) - sig_{t-1}(p - vel)| を返す。
[[nodiscard]] std::vector<float> flickerMap(const GBuffer& g,
	const std::vector<float>& cur, const std::vector<float>& prev)
{
	std::vector<float> out(static_cast<std::size_t>(W) * H, 0.0f);
	for (int y = 0; y < H; ++y)
	{
		for (int x = 0; x < W; ++x)
		{
			const GBufferPixel& c = g.readPixel(x, y);
			const float warped = bilinear(prev, static_cast<float>(x) - c.velocity.x,
				static_cast<float>(y) - c.velocity.y);
			out[static_cast<std::size_t>(y * W + x)] =
				std::abs(cur[static_cast<std::size_t>(y * W + x)] - warped);
		}
	}
	return out;
}

/// @brief float マップ [0,1] を 1 パネルとして合成画像 (RGBA) の指定 X オフセットに描く。
/// @param gain 値の増幅。heat=true なら赤チャネル強調 (flicker 用)。
void blitPanel(std::vector<std::uint8_t>& img, int imgW, int xoff,
	const std::vector<float>& m, float gain, bool heat)
{
	for (int y = 0; y < H; ++y)
	{
		for (int x = 0; x < W; ++x)
		{
			const float v = std::min(1.0f, m[static_cast<std::size_t>(y * W + x)] * gain);
			const auto c = static_cast<std::uint8_t>(v * 255.0f + 0.5f);
			const std::size_t i = (static_cast<std::size_t>(y) * imgW + (xoff + x)) * 4;
			img[i + 0] = c;
			img[i + 1] = heat ? static_cast<std::uint8_t>(c / 4) : c;
			img[i + 2] = heat ? static_cast<std::uint8_t>(c / 4) : c;
			img[i + 3] = 255;
		}
	}
}
} // namespace

TEST_CASE("TemporalContour: 視覚比較図 (raw/stabilized 輪郭 + flicker heatmap) を PNG 出力",
          "[contour][temporal][visual]")
{
	// Arrange: S1 平行移動シルエットを進め、対象フレームで 4 パネル比較図を作る。
	constexpr float kDx = 0.7f, kR = 40.0f;
	constexpr int kFrames = 12, kTarget = 11; // 履歴が十分溜まったフレームを描く
	const ContourParams cp;

	std::vector<float> rawPrev, stabPrev, gatePrev;
	GBuffer prevG;
	TemporalContourStabilizer stab;
	std::vector<float> rawCur, stabCur, gateCur, flkBase, flkStab;

	TemporalContourParams gateParams; gateParams.floorRawGate = true; // raw 近傍ゲート

	// Act
	for (int f = 0; f < kFrames; ++f)
	{
		GBuffer g; g.initialize(W, H); g.clear(); fillBackground(g);
		rasterizeDisc(g, 80.0f + kDx * static_cast<float>(f), 90.0f, kR, sgc::Vec2f{kDx, 0.0f});

		const std::vector<float> raw = detectContours(g, cp);
		const std::vector<float> stabd = stab.stabilize(g, prevG, raw, stabPrev, TemporalContourParams{});
		const std::vector<float> gated = stab.stabilize(g, prevG, raw, gatePrev, gateParams);

		if (f == kTarget)
		{
			rawCur = raw;
			stabCur = stabd;
			gateCur = gated;
			flkBase = flickerMap(g, raw, rawPrev);   // baseline (毎フレーム独立) の flicker
			flkStab = flickerMap(g, stabd, stabPrev); // stabilized の flicker
		}
		rawPrev = raw; stabPrev = stabd; gatePrev = gated; prevG = g;
	}

	REQUIRE(!flkBase.empty());

	// 4 パネル横並び: [raw 輪郭][stabilized 輪郭][baseline flicker][stabilized flicker]
	constexpr int kPanels = 4, kGap = 4;
	const int imgW = kPanels * W + (kPanels - 1) * kGap;
	std::vector<std::uint8_t> img(static_cast<std::size_t>(imgW) * H * 4, 0);
	for (auto& px : img) { px = 0; }

	blitPanel(img, imgW, 0 * (W + kGap), rawCur, 1.0f, false);
	blitPanel(img, imgW, 1 * (W + kGap), stabCur, 1.0f, false);
	blitPanel(img, imgW, 2 * (W + kGap), flkBase, 4.0f, true); // flicker は ×4 で強調
	blitPanel(img, imgW, 3 * (W + kGap), flkStab, 4.0f, true);

	const std::string out = std::string(MITIRU_SOURCE_DIR) + "/evidence/temporal_contour_s1.png";
	mitiru::util::savePng(out, img, imgW, H);

	// halo 修正の比較図: [stabilized 既定(halo あり)][stabilized +rawGate(halo 除去)]
	const int img2W = 2 * W + kGap;
	std::vector<std::uint8_t> img2(static_cast<std::size_t>(img2W) * H * 4, 0);
	blitPanel(img2, img2W, 0 * (W + kGap), stabCur, 1.0f, false);
	blitPanel(img2, img2W, 1 * (W + kGap), gateCur, 1.0f, false);
	const std::string out2 = std::string(MITIRU_SOURCE_DIR) + "/evidence/temporal_contour_halo_fix.png";
	mitiru::util::savePng(out2, img2, img2W, H);

	// 定量裏付け: stabilized の flicker 総量が baseline より小さい (右2枚が暗くなる根拠)。
	double sumBase = 0.0, sumStab = 0.0;
	for (float v : flkBase) { sumBase += v; }
	for (float v : flkStab) { sumStab += v; }
	UNSCOPED_INFO("flicker sum baseline = " << sumBase << " / stabilized = " << sumStab
		<< " / saved: " << out);
	REQUIRE(sumStab < sumBase);
}
