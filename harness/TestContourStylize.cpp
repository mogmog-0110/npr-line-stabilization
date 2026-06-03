/// @file TestContourStylize.cpp
/// @brief M4 後半（アーティスト制御）: 安定化済み輪郭への線幅プロファイル後処理の試作
/// @details 輪郭強度マップ [0,1] に「線幅(dilation 半径)」と「プロファイル(falloff/gamma)」の
///          2 つのアーティストノブを掛け、太さと硬さを制御できることを示す。比較図を
///          evidence/ に出力（研究プロトタイプ）。
///          注: 真の「入り抜き(arc-length taper)」はストローク弧長パラメータが要るため
///          object-space silhouette(SilhouetteExtract) との統合が必要 → future work。

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <sgc/math/Vec2.hpp>
#include <sgc/math/Vec3.hpp>

#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/ContourStylize.hpp>
#include <mitiru/render/GBuffer.hpp>
#include <mitiru/util/ImageWriter.hpp>

using namespace mitiru::render;

namespace
{
constexpr int W = 200, H = 200;

void fillBackground(GBuffer& g)
{
	GBufferPixel bg;
	bg.depth = 1.0f;
	bg.normal = sgc::Vec3f{0.0f, 0.0f, -1.0f};
	for (int y = 0; y < g.height(); ++y)
		for (int x = 0; x < g.width(); ++x) { g.writePixel(x, y, bg); }
}

void rasterizeDisc(GBuffer& g, float cx, float cy, float r)
{
	const float r2 = r * r;
	for (int y = 0; y < g.height(); ++y)
		for (int x = 0; x < g.width(); ++x)
		{
			const float dx = x - cx, dy = y - cy;
			if (dx * dx + dy * dy > r2) { continue; }
			GBufferPixel px; px.depth = 0.5f; px.normal = sgc::Vec3f{0, 0, -1}; px.objectId = 1;
			g.writePixel(x, y, px);
		}
}

// 線幅プロファイル本体は mitiru::render::stylizeContour へ昇格済み。
// 重複実装を持たずエンジン API を使う（重複実装を残さない）。

void blitGray(std::vector<std::uint8_t>& img, int imgW, int xoff, const std::vector<float>& m)
{
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x)
		{
			const auto v = static_cast<std::uint8_t>(std::min(1.0f,
				m[static_cast<std::size_t>(y * W + x)]) * 255.0f + 0.5f);
			const std::size_t i = (static_cast<std::size_t>(y) * imgW + (xoff + x)) * 4;
			img[i] = v; img[i + 1] = v; img[i + 2] = v; img[i + 3] = 255;
		}
}

[[nodiscard]] double totalInk(const std::vector<float>& m)
{
	double s = 0.0; for (float v : m) { s += v; } return s;
}
} // namespace

TEST_CASE("ContourStylize: 線幅プロファイルが太さ/硬さを制御できる（アーティスト制御 試作）",
          "[contour][stylize][research][visual]")
{
	// Arrange: 円盤シルエットの輪郭を抽出し、3 段階の線幅プロファイルを掛ける。
	GBuffer g; g.initialize(W, H); g.clear(); fillBackground(g);
	rasterizeDisc(g, 100.0f, 100.0f, 60.0f);
	const std::vector<float> base = detectContours(g, {});

	const std::vector<float> thin  = stylizeContour(base, W, H, {0.6f, 0.8f});
	const std::vector<float> med   = stylizeContour(base, W, H, {2.0f, 0.8f});
	const std::vector<float> thick = stylizeContour(base, W, H, {4.0f, 0.8f});

	// 4 パネル: [生輪郭][thin][medium][thick]
	constexpr int kGap = 4;
	const int imgW = 4 * W + 3 * kGap;
	std::vector<std::uint8_t> img(static_cast<std::size_t>(imgW) * H * 4, 0);
	blitGray(img, imgW, 0 * (W + kGap), base);
	blitGray(img, imgW, 1 * (W + kGap), thin);
	blitGray(img, imgW, 2 * (W + kGap), med);
	blitGray(img, imgW, 3 * (W + kGap), thick);
	const std::string out = std::string(MITIRU_SOURCE_DIR) + "/evidence/contour_width_profiles.png";
	mitiru::util::savePng(out, img, imgW, H);

	UNSCOPED_INFO("ink thin=" << totalInk(thin) << " med=" << totalInk(med)
		<< " thick=" << totalInk(thick) << " / saved: " << out);

	// Assert: 半径が大きいほど線が太い（総インク量が増える）。
	REQUIRE(totalInk(thin) < totalInk(med));
	REQUIRE(totalInk(med) < totalInk(thick));
}
