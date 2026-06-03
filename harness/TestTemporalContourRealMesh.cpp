/// @file TestTemporalContourRealMesh.cpp
/// @brief M4: 実メッシュ・実パイプライン経由の輪郭線時間安定化評価
/// @details 合成 GBuffer を手で埋める研究ハーネス(S1-S5)と違い、本テストは実際の
///          `DeferredPipeline` で動くキューブを描き、パイプラインが書いた velocity /
///          objectId を持つ GBuffer 上で TCF を測る。合成シーンの flicker 改善が
///          実描画経路でも再現することを確認し、「合成シーン限定」の限界(§6)を埋める。
///          CPU ソフトウェア deferred なので GPU 無しで決定的に走る。

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <mitiru/render/Camera3D.hpp>
#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/DeferredPipeline.hpp>
#include <mitiru/render/GBuffer.hpp>
#include <mitiru/render/Mesh.hpp>
#include <mitiru/render/RenderTexture.hpp>
#include <mitiru/render/Scene3D.hpp>
#include <mitiru/render/TemporalContour.hpp>

using namespace mitiru::render;

namespace
{
[[nodiscard]] float bilinear(const std::vector<float>& f, int w, int h,
                             float fx, float fy) noexcept
{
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

/// @brief TCF: cur と prev(reproject) の差の平均（objectId 対応が取れた画素のみ）。
/// @details velocity / objectId は実パイプラインが書いた値（cur / prevG）を使う。
[[nodiscard]] double tcf(const GBuffer& cur, const GBuffer& prevG,
                         const std::vector<float>& sigCur, const std::vector<float>& sigPrev)
{
	const int w = cur.width(), h = cur.height();
	double sum = 0.0;
	std::size_t n = 0;
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			const GBufferPixel& c = cur.readPixel(x, y);
			if (c.objectId == 0u) { continue; } // 背景は対象外
			const float sx = static_cast<float>(x) - c.velocity.x;
			const float sy = static_cast<float>(y) - c.velocity.y;
			if (sx < 0 || sx > w - 1 || sy < 0 || sy > h - 1) { continue; }
			const int ix = clampCoord(static_cast<int>(std::lround(sx)), w);
			const int iy = clampCoord(static_cast<int>(std::lround(sy)), h);
			if (prevG.readPixel(ix, iy).objectId != c.objectId) { continue; }
			const float warped = bilinear(sigPrev, w, h, sx, sy);
			sum += std::abs(sigCur[static_cast<std::size_t>(y * w + x)] - warped);
			++n;
		}
	}
	return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

/// @brief nodeId 付きキューブ 1 個を x 位置に描く（velocity 対応のため nodeId は固定で渡す）。
void renderMovingCube(DeferredPipeline& pipeline, const Mesh& cube, float x, int nodeId)
{
	Scene3D scene;
	Scene3D::RenderObject obj;
	obj.mesh = &cube;
	obj.material.diffuse = {1.0f, 0.5f, 0.2f, 1.0f};
	obj.position = {x, 0.0f, 0.0f};
	obj.nodeId = nodeId;
	scene.addObject(obj);
	scene.addLight(Light::directional({0.0f, -1.0f, 0.5f}));

	Camera3D camera;
	camera.setPosition({0.0f, 2.0f, -9.0f});
	camera.setTarget({0.0f, 0.0f, 0.0f});
	camera.setFov(1.047f);

	RenderTexture output(pipeline.gBuffer().width(), pipeline.gBuffer().height());
	pipeline.render(scene, camera, output);
}
} // namespace

TEST_CASE("TemporalContour: M4 実パイプライン経由の輪郭で proposed が baseline より flicker 低減",
          "[contour][temporal][research][realmesh]")
{
	// Arrange: 実 DeferredPipeline で動くキューブを描き、パイプラインが書いた
	// velocity / objectId を持つ GBuffer 上で TCF を baseline / proposed 比較。
	constexpr int W = 80, H = 80;
	constexpr int kFrames = 14;
	constexpr float kX0 = -1.3f, kStep = 0.2f; // X 平行移動 → 画面内で水平移動
	const ContourParams cp;

	auto pipeline = std::make_unique<DeferredPipeline>();
	pipeline->initialize(W, H, {32, 20.0f, 0.1f, 100.0f});
	const auto cube = Mesh::createCube(2.0f);

	std::vector<float> rawPrev, propPrev;
	TemporalContourStabilizer stab;
	double sumB0 = 0.0, sumP = 0.0;
	int measured = 0;

	// Act
	for (int f = 0; f < kFrames; ++f)
	{
		renderMovingCube(*pipeline, cube, kX0 + kStep * static_cast<float>(f), /*nodeId*/ 1);
		const GBuffer& cur = pipeline->gBuffer();
		const GBuffer& prevG = pipeline->previousGBuffer();

		const std::vector<float> raw = detectContours(cur, cp);
		const std::vector<float> prop = stab.stabilize(cur, prevG, raw, propPrev, TemporalContourParams{});

		if (f > 1) // f0: 履歴無し / f1: velocity 確立フレーム → f2 以降で計測
		{
			sumB0 += tcf(cur, prevG, raw, rawPrev);
			sumP += tcf(cur, prevG, prop, propPrev);
			++measured;
		}
		rawPrev = raw;
		propPrev = prop;
	}

	REQUIRE(measured > 0);
	const double tcfB0 = sumB0 / measured;
	const double tcfP = sumP / measured;
	const double improvement = (tcfB0 - tcfP) / tcfB0;

	UNSCOPED_INFO("M4 (real mesh) TCF baseline = " << tcfB0);
	UNSCOPED_INFO("M4 (real mesh) TCF proposed = " << tcfP);
	UNSCOPED_INFO("M4 improvement = " << (improvement * 100.0) << " %");

	// Assert: 実パイプライン経由でも安定化が flicker を下げる（合成シーンの結果を再現）。
	REQUIRE(tcfB0 > 0.0);
	REQUIRE(tcfP < tcfB0);
}
