/// @file TestToonComparison.cpp
/// @brief トゥーンシェード + 輪郭線の 3 手法比較（実モデル・カメラオービット）
/// @details Kenney CC0 キャラを固定し、カメラを周回させて 3 パネル連番を生成する:
///            [A] 無対策      — screen-space 輪郭を毎フレーム独立に描く (B0)
///            [B] 一般的手法  — 背面法 (inverted hull)。法線方向に膨らませた殻のうち
///                              カメラに背を向けた三角形のみ黒で描く（業界定番）
///            [C] 新手法      — screen-space 輪郭 + 時間安定化 (P-gate)
///          いずれも GBuffer から量子化ライティング（トゥーンシェード）を合成。
///          出力: evidence/toon_compare/frame_NNNN.png（3 パネル横並び）。
///          動画化: ffmpeg -i frame_%04d.png -r 30 out.mp4
///
/// hidden タグ [.tooncmp] — 生成時のみ明示実行: mitiru_tests.exe "[tooncmp]"


#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <mitiru/render/Camera3D.hpp>
#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/ContourStylize.hpp>
#include <mitiru/render/DeferredPipeline.hpp>
#include <mitiru/render/Mesh.hpp>
#include <mitiru/render/MeshNormalizer.hpp>
#include <mitiru/render/ObjLoader.hpp>
#include <mitiru/render/RenderTexture.hpp>
#include <mitiru/render/Scene3D.hpp>
#include <mitiru/render/GltfLoader.hpp>
#include <mitiru/util/ImageWriter.hpp>

#include "ResearchContourOps.hpp"

using namespace mitiru::render;

namespace
{
constexpr int W = 320, H = 320;
constexpr int kFrames = 36;
const sgc::Vec3f kObjPos{0.0f, -1.1f, 0.0f}; // フレーム中央に来るよう下げる

/// @brief 法線方向に膨らませた殻メッシュ（インデックスは後で視点フィルタ）。
/// @details プロ実装に倣い **位置で頂点を溶接して法線を平均（スムーズ法線）** してから
///          押し出す。生の per-face 法線で押し出すとハードエッジで殻が割れ、
///          フレームごとに割れ目が明滅してチラつきの源になる。
///          （距離による押し出し量補正は、本比較ではカメラ軌道半径が一定のため省略。
///            実運用では eps ∝ カメラ距離 にして画面上の線幅を一定に保つ。）
[[nodiscard]] Mesh makeHullBase(const Mesh& src, float eps)
{
	std::vector<Vertex3D> verts = src.vertices();

	// 位置 (量子化) → 平均法線 のマップでスムーズ法線を作る。
	auto key = [](sgc::Vec3f p) {
		const auto q = [](float v) { return static_cast<long long>(std::llround(v * 1000.0f)); };
		return std::to_string(q(p.x)) + "," + std::to_string(q(p.y)) + "," + std::to_string(q(p.z));
	};
	std::unordered_map<std::string, sgc::Vec3f> sum;
	for (const auto& v : verts) { sum[key(v.position)] = sum[key(v.position)] + v.normal; }

	for (auto& v : verts)
	{
		const sgc::Vec3f s = sum[key(v.position)];
		const float len = std::sqrt(s.dot(s));
		const sgc::Vec3f n = (len > 1e-6f) ? s * (1.0f / len) : v.normal;
		v.position = v.position + n * eps;
	}
	Mesh hull;
	hull.setVertices(std::move(verts));
	hull.setIndices(src.indices());
	return hull;
}

/// @brief カメラに背を向けた三角形だけ残す（背面法の front-face cull を手動再現）。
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
		const sgc::Vec3f centroid = (a + b + c) * (1.0f / 3.0f);
		if (n.dot(centroid - camPos) > 0.0f) // カメラに背を向けている
		{
			out.push_back(idx[i]); out.push_back(idx[i + 1]); out.push_back(idx[i + 2]);
		}
	}
	return out;
}

[[nodiscard]] Camera3D orbitCamera(int f, float speed, float dist, float heightFactor)
{
	const float th = speed * static_cast<float>(f);
	Camera3D cam;
	cam.setPosition({dist * std::sin(th), dist * heightFactor, -dist * std::cos(th)});
	cam.setTarget({0.0f, 0.0f, 0.0f});
	cam.setFov(1.047f);
	return cam;
}

void renderScene(DeferredPipeline& p, const Scene3D& s, const Camera3D& cam)
{
	RenderTexture out(W, H);
	p.render(s, cam, out);
}

/// @brief GBuffer からトゥーンシェード（量子化ライティング）の RGB float 画像を作る。
[[nodiscard]] std::vector<float> toonShade(const GBuffer& g)
{
	const sgc::Vec3f L = sgc::Vec3f{-0.4f, 0.8f, -0.45f}.normalized(); // 光source方向(表面→光)
	std::vector<float> rgb(static_cast<std::size_t>(W) * H * 3, 0.96f); // 背景: 紙白
	for (int y = 0; y < H; ++y)
	{
		for (int x = 0; x < W; ++x)
		{
			const GBufferPixel& px = g.readPixel(x, y);
			if (px.objectId == 0u) { continue; }
			const float d = std::max(0.0f, px.normal.dot(L));
			const float band = d > 0.55f ? 1.0f : (d > 0.25f ? 0.62f : 0.38f); // 3 段
			const std::size_t i = (static_cast<std::size_t>(y) * W + x) * 3;
			rgb[i + 0] = px.albedo.r * band;
			rgb[i + 1] = px.albedo.g * band;
			rgb[i + 2] = px.albedo.b * band;
		}
	}
	return rgb;
}

/// @brief トゥーン画像へ輪郭線（強度 [0,1]）を黒線として焼き込む。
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

/// @brief RGB float パネルを合成画像 (RGBA8) の xoff へ転写する。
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

/// @brief glTF/glb/VRM の全メッシュ・全プリミティブを 1 つの Mesh に結合して読む。
/// @details `loadGltfMeshFromFile` は最初のプリミティブのみ返すため、VRM のような
///          複数パーツ（顔・髪・服…）のモデルでは部分メッシュになる。ここで結合する。
[[nodiscard]] std::optional<Mesh> loadGltfMerged(const std::string& path)
{
	auto scene = loadGltfSceneFromFile(path);
	if (!scene) { return std::nullopt; }
	std::vector<Vertex3D> verts;
	std::vector<std::uint32_t> idx;
	for (const auto& gm : scene->meshes)
	{
		for (const auto& prim : gm.primitives)
		{
			const auto off = static_cast<std::uint32_t>(verts.size());
			verts.insert(verts.end(), prim.vertices.begin(), prim.vertices.end());
			for (const auto i : prim.indices) { idx.push_back(off + i); }
		}
	}
	if (verts.empty() || idx.empty()) { return std::nullopt; }
	Mesh m;
	m.setVertices(std::move(verts));
	m.setIndices(std::move(idx));
	return m;
}

/// @brief 拡張子でローダーを振り分ける（.obj / .gltf/.glb/.vrm）。
[[nodiscard]] std::optional<Mesh> loadAnyMesh(const std::string& path)
{
	const auto dot = path.rfind('.');
	const std::string ext = (dot == std::string::npos) ? "" : path.substr(dot);
	if (ext == ".obj") { return loadObjFromFile(path); }
	return loadGltfMerged(path);
}

void addCharacter(Scene3D& s, const Mesh& m)
{
	Scene3D::RenderObject o;
	o.mesh = &m;
	o.material.diffuse = {0.95f, 0.62f, 0.35f, 1.0f};
	o.position = kObjPos;
	o.nodeId = 1;
	s.addObject(o);
	s.addLight(Light::directional({0.4f, -0.8f, 0.45f}));
}
} // namespace

TEST_CASE("ToonComparison: 無対策 / 背面法 / 新手法 の 3 パネル比較連番を複数モデルで生成",
          "[.tooncmp][contour][research]")
{
	// panel C = dropout-fill（ResearchContourOps.hpp）。EMA ブレンドは 1px 線を必然的に
	// ぼかす（「無対策が一番綺麗/新手法はぼやける」指摘の原因）ため、raw を不変に保ち
	// 瞬間欠落のみ補填する演算子へ差し替え。S6 で定量検証済みの構成。
	const research::DropoutFillParams dfp;
	// 「太すぎ/ぼやけ」対策: dilation なし (lineWidth=0)、cutoff で淡い値を切る。
	// 線の薄さは frontSideThin（段差の手前側 1px のみ残す）と合わせて確保。
	ContourStylizeParams style;
	style.lineWidth = 0.0f;
	style.profileGamma = 1.0f;
	style.cutoff = 0.3f;
	// 高密度メッシュ(VRM)では滑らかな曲率変化まで内側線として拾うため法線しきい値を上げる。
	ContourParams cp;
	cp.normalThreshold = 0.55f;

	// tree-stress: 速い軌道 + 遠距離 = 細い枝がサブピクセル化し raw が実際に欠落する
	// 「baseline が本当にチラつく」シーン（Task 3）。
	struct ModelDef { const char* name; const char* file; float size; float speed; float dist; };
	const ModelDef models[] = {
		{"character", "kenney/character-a.obj", 3.0f, 0.06f, 6.0f},
		{"car", "kenney/sedan-sports.obj", 3.6f, 0.06f, 6.0f},
		{"tree", "kenney/tree_oak.obj", 3.6f, 0.06f, 6.0f},
		{"cat", "kenney/animal-cat.obj", 2.8f, 0.06f, 6.0f},
		{"tree-stress", "kenney/tree_oak.obj", 4.0f, 0.18f, 12.0f},
		// ニコニ立体ちゃん (アリシア・ソリッド) ©dwango — VRM(glb)。髪・服など
		// 曲面と薄物が多く内側線のチラつきが出やすい、アニメ調研究の事実上の標準級モデル。
		{"alicia", "alicia/Alicia_VRM/Alicia/VRM/AliciaSolid.vrm", 3.2f, 0.06f, 4.6f},
	};

	constexpr int kGap = 4;
	const int imgW = 3 * W + 2 * kGap;

	for (const auto& md : models)
	{
		auto mesh = loadAnyMesh(
			std::string(MITIRU_SOURCE_DIR) + "/assets/research/" + md.file);
		REQUIRE(mesh.has_value());
		MeshNormalizer::normalize(*mesh, md.size);
		// 殻の厚み: 距離 5.5 / 320px で約 1.5px 相当（0.12 は ~3px で太すぎた）
		const Mesh hullBase = makeHullBase(*mesh, 0.03f);

		auto pipeAC = std::make_unique<DeferredPipeline>();
		auto pipeB = std::make_unique<DeferredPipeline>();
		pipeAC->initialize(W, H, {32, 20.0f, 0.1f, 100.0f});
		pipeB->initialize(W, H, {32, 20.0f, 0.1f, 100.0f});

		const std::string dir = std::string(MITIRU_SOURCE_DIR) + "/evidence/toon_compare/" + md.name;
		std::filesystem::create_directories(dir);

		// 多視点ターンテーブル: ピッチ 3 段 × ヨー kFrames。ビューアでドラッグ操作する。
		constexpr float kPitch[3] = {0.05f, 0.25f, 0.6f}; // 下から / 目線 / 見下ろし
		for (int p = 0; p < 3; ++p)
		{
		std::vector<float> prevStable; // 安定化履歴はピッチ系列ごとに独立
		for (int f = 0; f < kFrames; ++f)
		{
			const Camera3D cam = orbitCamera(f, md.speed, md.dist, kPitch[p]);

			// ── 共通ベース: 背面法（殻つき）トゥーン。プロ構成の土台 ──
			Mesh hull = hullBase;
			hull.setIndices(filterBackfaces(hullBase, kObjPos, cam.position()));
			Scene3D sceneB;
			addCharacter(sceneB, *mesh);
			Scene3D::RenderObject hullObj;
			hullObj.mesh = &hull;
			hullObj.material.diffuse = {0.02f, 0.02f, 0.02f, 1.0f};
			hullObj.position = kObjPos;
			hullObj.nodeId = 2;
			sceneB.addObject(hullObj);
			renderScene(*pipeB, sceneB, cam);
			const std::vector<float> base = toonShade(pipeB->gBuffer());

			// ── 内側線: 殻なしシーンの screen-space 輪郭（薄線化 1px）──
			Scene3D sceneAC;
			addCharacter(sceneAC, *mesh);
			renderScene(*pipeAC, sceneAC, cam);
			const std::vector<float> raw = research::frontSideThin(pipeAC->gBuffer(),
				detectContours(pipeAC->gBuffer(), cp));
			const std::vector<float> filled = research::dropoutFill(pipeAC->gBuffer(),
				pipeAC->previousGBuffer(), raw, prevStable, dfp);
			prevStable = filled;

			// ── パネル構成（プロの実態に合わせた比較）──
			//  A: 背面法 + 内側線(無安定化)   = 現状のプロ構成（内側線がチラつく）
			//  B: 背面法のみ                  = 内側線なしの対照（情報が減る）
			//  C: 背面法 + 内側線(dropout-fill) = 提案（チラつく部分だけ安定化）
			std::vector<float> panelA = base;
			compositeLine(panelA, stylizeContour(raw, W, H, style));
			const std::vector<float>& panelB = base;
			std::vector<float> panelC = base;
			compositeLine(panelC, stylizeContour(filled, W, H, style));

			// ── 合成・出力 ──
			std::vector<std::uint8_t> img(static_cast<std::size_t>(imgW) * H * 4, 30);
			blitPanel(img, imgW, 0 * (W + kGap), panelA);
			blitPanel(img, imgW, 1 * (W + kGap), panelB);
			blitPanel(img, imgW, 2 * (W + kGap), panelC);
			mitiru::util::saveFrameSequence(dir, "p" + std::to_string(p), f, img, imgW, H);
		}
		} // pitch loop

		REQUIRE(std::filesystem::exists(dir + "/p0_0000.png"));
		REQUIRE(std::filesystem::exists(dir + "/p2_0035.png"));
	}
}
