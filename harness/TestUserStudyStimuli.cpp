/// @file TestUserStudyStimuli.cpp
/// @brief ユーザスタディ刺激（シーン×条件のフレーム連番）生成ハーネス
/// @details 計画した 4 条件に従い、
///          3 シーン (translate=平行移動キューブ / rotate=回転キャラ / cross=すれ違い) ×
///          4 条件 (B0 / P / P-gate / EMA) のフレームを
///          `evidence/stimuli/<scene>/<cond>/frame_NNNN.png` に出力（saveFrameSequence）。
///          rotate/cross は Kenney CC0 アセット（assets/research/kenney/）の実メッシュを使用。
///          動画化は外部 ffmpeg: `ffmpeg -i frame_%04d.png -r 30 out.mp4`。
///
/// hidden タグ [.stimuli] — 通常の ctest では走らない。生成時のみ明示実行:
///   mitiru_tests.exe "[stimuli]"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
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
#include <mitiru/render/TemporalContour.hpp>
#include <mitiru/util/ImageWriter.hpp>

using namespace mitiru::render;

namespace
{
constexpr int W = 160, H = 160;
constexpr int kFrames = 36;

/// @brief 共通カメラでシーンを 1 フレーム描く。
void renderScene(DeferredPipeline& pipeline, const Scene3D& scene)
{
	Camera3D camera;
	camera.setPosition({0.0f, 2.0f, -9.0f});
	camera.setTarget({0.0f, 0.0f, 0.0f});
	camera.setFov(1.047f);
	RenderTexture output(W, H);
	pipeline.render(scene, camera, output);
}

/// @brief 輪郭強度 [0,1] を白線/黒地の RGBA8 に変換する。
[[nodiscard]] std::vector<std::uint8_t> toRgba(const std::vector<float>& m)
{
	std::vector<std::uint8_t> img(m.size() * 4, 0);
	for (std::size_t i = 0; i < m.size(); ++i)
	{
		const auto v = static_cast<std::uint8_t>(std::min(1.0f, m[i]) * 255.0f + 0.5f);
		img[i * 4 + 0] = v; img[i * 4 + 1] = v; img[i * 4 + 2] = v; img[i * 4 + 3] = 255;
	}
	return img;
}

/// @brief Kenney OBJ を読み込み、サイズ正規化したメッシュを返す（失敗で nullopt）。
[[nodiscard]] std::optional<Mesh> loadKenney(const char* file, float size)
{
	const std::string path = std::string(MITIRU_SOURCE_DIR) + "/assets/research/kenney/" + file;
	auto mesh = loadObjFromFile(path);
	if (mesh) { MeshNormalizer::normalize(*mesh, size); }
	return mesh;
}
} // namespace

TEST_CASE("UserStudyStimuli: 3 シーン × 4 条件の輪郭線フレーム連番を生成",
          "[.stimuli][contour][research]")
{
	// Arrange: 条件。
	TemporalContourParams prop;                                   // P
	TemporalContourParams gate;  gate.floorRawGate = true;        // P-gate
	TemporalContourParams naive; naive.useVelocity = false;       // EMA: reproject 無し
	naive.useObjId = false; naive.useHysteresis = false;
	struct Cond { const char* name; bool stabilized; TemporalContourParams p; };
	const Cond conds[] = {
		{"B0", false, {}}, {"P", true, prop}, {"P-gate", true, gate}, {"EMA", true, naive},
	};

	// メッシュ（Kenney CC0 + 立方体）。
	const auto cube = Mesh::createCube(2.0f);
	const auto chara = loadKenney("character-a.obj", 3.5f);
	const auto bunny = loadKenney("animal-bunny.obj", 2.5f);
	REQUIRE(chara.has_value());
	REQUIRE(bunny.has_value());

	// シーン: フレーム番号 → Scene3D を構築するラムダ。
	struct SceneDef { const char* name; std::function<void(Scene3D&, int)> setup; };
	const auto addObj = [](Scene3D& s, const Mesh* m, sgc::Vec3f pos, sgc::Vec3f rot, int nodeId) {
		Scene3D::RenderObject o;
		o.mesh = m; o.material.diffuse = {1.0f, 0.5f, 0.2f, 1.0f};
		o.position = pos; o.rotation = rot; o.nodeId = nodeId;
		s.addObject(o);
		s.addLight(Light::directional({0.0f, -1.0f, 0.5f}));
	};
	const SceneDef scenes[] = {
		{"translate", [&](Scene3D& s, int f) {
			addObj(s, &cube, {-1.4f + 0.08f * f, 0.0f, 0.0f}, {}, 1);
		}},
		{"rotate", [&](Scene3D& s, int f) {
			addObj(s, &*chara, {0.0f, -0.5f, 0.0f}, {0.0f, 0.12f * f, 0.0f}, 1);
		}},
		{"cross", [&](Scene3D& s, int f) {
			addObj(s, &*bunny, {-2.2f + 0.12f * f, 0.0f, 0.5f}, {}, 1);  // 奥 → 右へ
			addObj(s, &*bunny, {2.2f - 0.12f * f, 0.0f, -0.5f}, {}, 2);  // 手前 → 左へ
		}},
	};

	const ContourParams cp;
	const ContourStylizeParams style{1.5f, 0.8f};
	const std::string root = std::string(MITIRU_SOURCE_DIR) + "/evidence/stimuli";

	// Act: シーン × 条件でフレームを生成・連番出力。
	for (const auto& sc : scenes)
	{
		for (const auto& cond : conds)
		{
			const std::string dir = root + "/" + sc.name + "/" + cond.name;
			std::filesystem::create_directories(dir);

			auto pipeline = std::make_unique<DeferredPipeline>();
			pipeline->initialize(W, H, {32, 20.0f, 0.1f, 100.0f});

			std::vector<float> prevStable;
			TemporalContourStabilizer stab;
			for (int f = 0; f < kFrames; ++f)
			{
				Scene3D scene;
				sc.setup(scene, f);
				renderScene(*pipeline, scene);

				const std::vector<float> raw = detectContours(pipeline->gBuffer(), cp);
				std::vector<float> line = raw;
				if (cond.stabilized)
				{
					line = stab.stabilize(pipeline->gBuffer(), pipeline->previousGBuffer(),
						raw, prevStable, cond.p);
					prevStable = line;
				}
				const std::vector<float> styled = stylizeContour(line, W, H, style);
				mitiru::util::saveFrameSequence(dir, "frame", f, toRgba(styled), W, H);
			}
		}
	}

	// Assert: 各シーン × 条件の最初と最後のフレームが実在する。
	for (const auto& sc : scenes)
	{
		for (const auto& cond : conds)
		{
			const std::string dir = root + "/" + sc.name + "/" + std::string(cond.name);
			REQUIRE(std::filesystem::exists(dir + "/frame_0000.png"));
			REQUIRE(std::filesystem::exists(dir + "/frame_0035.png"));
		}
	}
}
