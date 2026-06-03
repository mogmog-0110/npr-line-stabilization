/// @file TestClothDemo.cpp
/// @brief 「現場で起きている現象」デモ: 変形メッシュ（揺れる布）の動的シワ線
/// @details MToon 構成（背面法+テクスチャ描き込み）がカバーできない領域の実演:
///            - 布のシワ（折れ線）は変形で毎フレーム生まれ・動き・消える
///            - 背面法はオクルージョン境界しか描けない → シワ線はゼロ
///            - テクスチャには動くシワを事前に描けない
///            - screen-space 検出だけがシワ線を出せるが、生のままだとチラつく ← 解くべき問題
///          3 パネル: [A 背面法のみ（シワ線ゼロ）] [B +screen-space 生（チラつく）]
///                    [C +dropout-fill 安定化（提案）]
///          出力: evidence/cloth_demo/frame_NNNN.png（シームレスループ 72 フレーム）
///
///          ※既知の正直な制約: エンジンの velocity は剛体変換前提のため、
///            頂点単位の変形では velocity≈0 になる。布は画面上ほぼ静止なので
///            同一画素履歴で補填が成立するが、大きく動く変形体には per-vertex velocity が
///            必要。
///
/// hidden タグ [.clothdemo] — 生成時のみ明示実行: mitiru_tests.exe "[clothdemo]"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <mitiru/render/Camera3D.hpp>
#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/ContourStylize.hpp>
#include <mitiru/render/DeferredPipeline.hpp>
#include <mitiru/render/Mesh.hpp>
#include <mitiru/render/RenderTexture.hpp>
#include <mitiru/render/Scene3D.hpp>
#include <mitiru/util/ImageWriter.hpp>

#include "ResearchContourOps.hpp"

using namespace mitiru::render;

namespace
{
constexpr int W = 320, H = 320;
constexpr int kFrames = 72;
constexpr int kGrid = 96;            // 布グリッド分割（細かいほど布らしい）
constexpr float kSize = 4.4f;        // 布の一辺 (world)
constexpr float kTwoPi = 6.2831853f;

/// @brief 吊りカーテンの高さ場。上端固定・下ほど揺れる。折り目は曲がって流れ、
///        折れの強さを場所×時間で変調する（検出しきい値の境界を行き来 → raw がちぎれて
///        チラつき、安定化で連続線になる＝B/C の差が見える設計）。
///        時間項は phase の整数倍のみ → kFrames でシームレスループ。
[[nodiscard]] float clothHeight(float x, float y, float t)
{
	const float half = kSize * 0.5f;
	const float sway = 0.15f + 0.85f * (half - y) / kSize; // 上端固定 → 下ほど振れる

	// 曲がって流れる折り目（三角波の位相を y と時間で曲げる）
	const float u = 0.9f * x + 0.10f * std::sin(t) * y + 0.3f * std::sin(0.7f * y + t);
	const float tri = std::abs(2.0f * (u - std::floor(u)) - 1.0f);
	// 折れの強さの変調: 線の一部が検出しきい値を割る → raw は破線状に明滅
	const float creaseAmp = 0.22f * sway
		* (0.5f + 0.5f * std::sin(1.3f * y + 2.0f * t + 0.6f * x)); // 0 まで落ちる区間を作る
	// 大きなうねり
	const float swell = 0.12f * sway * std::sin(1.4f * x + 0.9f * y + t);
	return creaseAmp * tri + swell;
}

/// @brief 変形した布メッシュを生成する（毎フレーム呼ぶ）。法線は有限差分。
[[nodiscard]] Mesh makeCloth(float phase)
{
	std::vector<Vertex3D> verts;
	verts.reserve(static_cast<std::size_t>(kGrid + 1) * (kGrid + 1));
	const float step = kSize / kGrid, half = kSize * 0.5f, eps = step * 0.5f;
	for (int j = 0; j <= kGrid; ++j)
	{
		for (int i = 0; i <= kGrid; ++i)
		{
			const float x = -half + step * i, y = -half + step * j;
			Vertex3D v;
			v.position = {x, y, clothHeight(x, y, phase)};
			const float dzdx = (clothHeight(x + eps, y, phase) - clothHeight(x - eps, y, phase)) / (2 * eps);
			const float dzdy = (clothHeight(x, y + eps, phase) - clothHeight(x, y - eps, phase)) / (2 * eps);
			// カメラ(-z 側)を向く法線（+z 向きだと常に最暗バンドになり線も見えない）
			const sgc::Vec3f n{dzdx, dzdy, -1.0f};
			v.normal = n * (1.0f / std::sqrt(n.dot(n)));
			verts.push_back(v);
		}
	}
	std::vector<std::uint32_t> idx;
	idx.reserve(static_cast<std::size_t>(kGrid) * kGrid * 6);
	for (int j = 0; j < kGrid; ++j)
	{
		for (int i = 0; i < kGrid; ++i)
		{
			const auto a = static_cast<std::uint32_t>(j * (kGrid + 1) + i);
			const auto b = a + 1, c = a + (kGrid + 1), d = c + 1;
			idx.insert(idx.end(), {a, c, b, b, c, d});
		}
	}
	Mesh m;
	m.setVertices(std::move(verts));
	m.setIndices(std::move(idx));
	return m;
}

/// @brief カメラに背を向けた三角形だけ残す（背面法、TestToonComparison と同方式）。
[[nodiscard]] std::vector<std::uint32_t> filterBackfaces(
	const Mesh& hull, sgc::Vec3f objPos, sgc::Vec3f camPos)
{
	const auto& v = hull.vertices();
	const auto& idx = hull.indices();
	std::vector<std::uint32_t> out;
	out.reserve(idx.size());
	for (std::size_t i = 0; i + 2 < idx.size(); i += 3)
	{
		const sgc::Vec3f a = v[idx[i]].position + objPos;
		const sgc::Vec3f b = v[idx[i + 1]].position + objPos;
		const sgc::Vec3f c = v[idx[i + 2]].position + objPos;
		const sgc::Vec3f n = (b - a).cross(c - a);
		if (n.dot((a + b + c) * (1.0f / 3.0f) - camPos) > 0.0f)
		{
			out.push_back(idx[i]); out.push_back(idx[i + 1]); out.push_back(idx[i + 2]);
		}
	}
	return out;
}

[[nodiscard]] Mesh makeHull(const Mesh& src, float eps)
{
	std::vector<Vertex3D> verts = src.vertices();
	for (auto& v : verts) { v.position = v.position + v.normal * eps; } // 法線は滑らか（格子）
	Mesh hull;
	hull.setVertices(std::move(verts));
	hull.setIndices(src.indices());
	return hull;
}

[[nodiscard]] std::vector<float> toonShade(const GBuffer& g)
{
	const sgc::Vec3f L = sgc::Vec3f{-0.7f, 0.35f, -0.62f}.normalized(); // 斜光でプリーツ陰影を出す
	std::vector<float> rgb(static_cast<std::size_t>(W) * H * 3, 0.96f);
	for (int y = 0; y < H; ++y)
	{
		for (int x = 0; x < W; ++x)
		{
			const GBufferPixel& px = g.readPixel(x, y);
			if (px.objectId == 0u) { continue; }
			const float d = std::max(0.0f, px.normal.dot(L));
			const float band = d > 0.72f ? 1.0f : (d > 0.45f ? 0.8f : 0.6f); // 黒線が沈まない明るさ
			const std::size_t i = (static_cast<std::size_t>(y) * W + x) * 3;
			rgb[i + 0] = 0.55f * band;  // 布: 青系
			rgb[i + 1] = 0.68f * band;
			rgb[i + 2] = 0.92f * band;
		}
	}
	return rgb;
}

void compositeLine(std::vector<float>& rgb, const std::vector<float>& line)
{
	for (std::size_t p = 0; p < line.size(); ++p)
	{
		const float l = std::min(1.0f, line[p]);
		rgb[p * 3 + 0] *= (1.0f - l);
		rgb[p * 3 + 1] *= (1.0f - l);
		rgb[p * 3 + 2] *= (1.0f - l);
	}
}

void blitPanel(std::vector<std::uint8_t>& img, int imgW, int xoff, const std::vector<float>& rgb)
{
	for (int y = 0; y < H; ++y)
	{
		for (int x = 0; x < W; ++x)
		{
			const std::size_t s = (static_cast<std::size_t>(y) * W + x) * 3;
			const std::size_t d = (static_cast<std::size_t>(y) * imgW + (xoff + x)) * 4;
			img[d + 0] = static_cast<std::uint8_t>(std::min(1.0f, rgb[s + 0]) * 255.0f + 0.5f);
			img[d + 1] = static_cast<std::uint8_t>(std::min(1.0f, rgb[s + 1]) * 255.0f + 0.5f);
			img[d + 2] = static_cast<std::uint8_t>(std::min(1.0f, rgb[s + 2]) * 255.0f + 0.5f);
			img[d + 3] = 255;
		}
	}
}
} // namespace

TEST_CASE("ClothDemo: 動く布のシワ線 — 背面法では出ず / 生はチラつき / 提案で安定",
          "[.clothdemo][contour][research]")
{
	const sgc::Vec3f objPos{0.0f, 0.0f, 0.0f};
	Camera3D cam;
	cam.setPosition({0.6f, 1.4f, -5.2f});
	cam.setTarget({0.0f, 0.0f, 0.0f});
	cam.setFov(1.047f);

	auto pipeLines = std::make_unique<DeferredPipeline>(); // 布のみ（線検出用）
	auto pipeHull = std::make_unique<DeferredPipeline>();  // 布 + 殻（ベース絵用）
	pipeLines->initialize(W, H, {32, 20.0f, 0.1f, 100.0f});
	pipeHull->initialize(W, H, {32, 20.0f, 0.1f, 100.0f});

	ContourParams cp;
	cp.normalThreshold = 0.18f; // 変調された折れの一部がしきい値を割る = raw が破線状に明滅
	research::DropoutFillParams dfp;
	dfp.histThreshold = 0.3f;  // 破線の谷も履歴があれば埋める
	dfp.decay = 0.85f;         // 補填を長めに保持（消えた線は ~6f でフェード）
	ContourStylizeParams style;
	style.lineWidth = 0.5f;    // 視認用に少しだけ（≈1.5px）
	style.cutoff = 0.12f;      // 境界上の破線を消しすぎない（0.3 は強すぎた）

	std::vector<float> prevStable;
	Mesh prevCloth; // 前フレームの変形済みメッシュ → per-vertex velocity
	double sumInkRaw = 0.0, sumInkFilled = 0.0; // B/C の差の客観値
	const std::string dir = std::string(MITIRU_SOURCE_DIR) + "/evidence/cloth_demo";
	std::filesystem::create_directories(dir);

	constexpr int kGap = 4;
	const int imgW = 3 * W + 2 * kGap;

	for (int f = 0; f < kFrames; ++f)
	{
		const float phase = kTwoPi * static_cast<float>(f) / kFrames; // シームレスループ
		const Mesh cloth = makeCloth(phase);

		// ── 線検出用: 布のみ（prevMesh で変形の per-vertex velocity を出す）──
		Scene3D sceneL;
		{
			Scene3D::RenderObject o;
			o.mesh = &cloth;
			o.prevMesh = (f > 0) ? &prevCloth : nullptr; // #18
			o.material.diffuse = {0.55f, 0.68f, 0.92f, 1.0f};
			o.position = objPos;
			o.nodeId = 1;
			sceneL.addObject(o);
			sceneL.addLight(Light::directional({0.35f, -0.5f, 0.85f}));
		}
		RenderTexture rtL(W, H);
		pipeLines->render(sceneL, cam, rtL);
		const std::vector<float> raw = research::frontSideThin(pipeLines->gBuffer(),
			detectContours(pipeLines->gBuffer(), cp));
		const std::vector<float> filled = research::dropoutFill(pipeLines->gBuffer(),
			pipeLines->previousGBuffer(), raw, prevStable, dfp);
		prevStable = filled;
		prevCloth = cloth; // 次フレームの prevMesh 用
		if (f > 0)
		{
			for (float v : raw) { sumInkRaw += v; }
			for (float v : filled) { sumInkFilled += v; }
		}

		// ── ベース絵用: 布 + 背面法殻 ──
		Mesh hull = makeHull(cloth, 0.03f);
		hull.setIndices(filterBackfaces(hull, objPos, cam.position()));
		Scene3D sceneH = sceneL; // 布 + ライトをコピー
		{
			Scene3D::RenderObject o;
			o.mesh = &hull;
			o.material.diffuse = {0.02f, 0.02f, 0.02f, 1.0f};
			o.position = objPos;
			o.nodeId = 2;
			sceneH.addObject(o);
		}
		RenderTexture rtH(W, H);
		pipeHull->render(sceneH, cam, rtH);
		const std::vector<float> base = toonShade(pipeHull->gBuffer());

		// ── パネル: [A 背面法のみ] [B +生シワ線] [C +安定化シワ線] ──
		const std::vector<float>& panelA = base;
		std::vector<float> panelB = base;
		compositeLine(panelB, stylizeContour(raw, W, H, style));
		std::vector<float> panelC = base;
		compositeLine(panelC, stylizeContour(filled, W, H, style));

		std::vector<std::uint8_t> img(static_cast<std::size_t>(imgW) * H * 4, 30);
		blitPanel(img, imgW, 0 * (W + kGap), panelA);
		blitPanel(img, imgW, 1 * (W + kGap), panelB);
		blitPanel(img, imgW, 2 * (W + kGap), panelC);
		mitiru::util::saveFrameSequence(dir, "frame", f, img, imgW, H);
	}

	REQUIRE(std::filesystem::exists(dir + "/frame_0000.png"));
	REQUIRE(std::filesystem::exists(dir + "/frame_0071.png"));

	// B/C の差が視認可能な規模であることの客観チェック:
	// fill が raw に対して総インクを 15% 以上足している（破線の谷を埋めた量）。
	const double fillGain = (sumInkFilled - sumInkRaw) / sumInkRaw;
	UNSCOPED_INFO("cloth fill gain (C が B に足した線量) = " << (fillGain * 100.0) << " %");
	CHECK(fillGain > 0.15);
}
