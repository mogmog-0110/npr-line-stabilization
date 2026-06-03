// windy_cloth — リアルタイム布 + ランダム風デモ (Game-as-DLL)
//
// 目的: NPR 輪郭線の時間安定化（dropout-fill）の効果を「実際に動くもの」で見せる。
//   - Verlet 質点-ばね布（上端固定）。任意の位置からランダムな強さの突風が吹く。
//   - 左パネル: screen-space シワ線 そのまま（チラつく）
//   - 右パネル: dropout-fill 安定化（提案）
//   - 同じ布・同じフレームなので、差は安定化だけ。
//
// 操作:  Space=突風を起こす  P=一時停止  R=布リセット  Esc=終了  (F12=スクショ/engine)
//
// 注: 描画は CPU ソフトウェア deferred（研究と同経路）。Debug ビルドでは ~20-40fps、
//     なめらかさ重視なら Release でビルドすること。

#include <mitiru/module/Game.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <mitiru/render/Camera3D.hpp>
#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/ContourStylize.hpp>
#include <mitiru/render/DeferredPipeline.hpp>
#include <mitiru/render/Light.hpp>
#include <mitiru/render/Mesh.hpp>
#include <mitiru/render/RenderTexture.hpp>
#include <mitiru/render/Scene3D.hpp>
#include <mitiru/render/TemporalContour.hpp>

namespace
{
using namespace mitiru;

constexpr int kRes = 208;        // オフスクリーン解像度（1 パネル）
constexpr int kGrid = 40;        // 布分割（41x41 質点）
constexpr float kSize = 4.2f;    // 布の一辺 (world)
constexpr float kRest = kSize / kGrid;
constexpr int kGap = 4;
constexpr int kFbW = kRes * 2 + kGap;

struct Gust
{
	float ox = 0, oy = 0;        // 発生位置（布ローカル）
	sgc::Vec3f dir{0, 0, 1};     // 吹く方向
	float peak = 8, t = 0, dur = 1.5f, radius = 1.2f;
};

[[nodiscard]] inline std::uint32_t packRgb(float r, float g, float b)
{
	const auto u = [](float v) {
		return static_cast<std::uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
	};
	return 0xFF000000u | (u(b) << 16) | (u(g) << 8) | u(r); // 0xAABBGGRR
}
} // namespace

struct ClothMemory
{
	// ── シミュレーション状態 ─────────────────────────
	std::vector<sgc::Vec3f> pos, prev;
	std::vector<Gust> gusts;
	std::uint32_t rng = 0x4d595df4u;
	float gustTimer = 0.8f;
	float simTime = 0.0f;
	bool paused = false;
	bool shotTaken = false;

	// ── 描画状態 ─────────────────────────────────────
	std::unique_ptr<render::DeferredPipeline> pipe;
	render::Mesh meshCur, meshPrev;
	bool hasPrevMesh = false;
	std::vector<float> prevStable;
	std::vector<std::uint32_t> fb;
	float windNow = 0.0f;

	// ── 乱数 (xorshift) ──────────────────────────────
	float frand() // [0,1)
	{
		rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
		return static_cast<float>(rng & 0xFFFFFF) / 16777216.0f;
	}

	[[nodiscard]] static int idx(int i, int j) { return j * (kGrid + 1) + i; }

	void resetCloth()
	{
		pos.assign(static_cast<std::size_t>(kGrid + 1) * (kGrid + 1), {});
		for (int j = 0; j <= kGrid; ++j)
		{
			for (int i = 0; i <= kGrid; ++i)
			{
				pos[idx(i, j)] = {-kSize * 0.5f + kRest * i,
				                  kSize * 0.5f - kRest * j, 0.0f};
			}
		}
		prev = pos;
		gusts.clear();
		prevStable.clear();
		hasPrevMesh = false;
	}

	void spawnGust(float strength)
	{
		Gust g;
		g.ox = -kSize * 0.4f + frand() * kSize * 0.8f;   // 任意の位置から
		g.oy = -kSize * 0.4f + frand() * kSize * 0.8f;
		g.dir = sgc::Vec3f{0.6f * (frand() - 0.5f), 0.3f * (frand() - 0.5f), 1.0f};
		g.dir = g.dir * (1.0f / std::sqrt(g.dir.dot(g.dir)));
		g.peak = strength * (0.6f + 0.8f * frand());     // ランダムな強さ
		g.dur = 0.9f + 1.4f * frand();
		g.radius = 0.9f + 1.3f * frand();
		gusts.push_back(g);
	}

	[[nodiscard]] sgc::Vec3f windAt(float x, float y) const
	{
		sgc::Vec3f w{0, 0, 0};
		for (const auto& g : gusts)
		{
			const float env = std::sin(3.14159f * g.t / g.dur); // 立ち上がり→減衰
			const float dx = x - g.ox, dy = y - g.oy;
			const float fall = std::exp(-(dx * dx + dy * dy) / (g.radius * g.radius));
			w = w + g.dir * (g.peak * env * fall);
		}
		return w;
	}

	void stepSim(float h)
	{
		// 突風の寿命・自動発生
		for (auto& g : gusts) { g.t += h; }
		gusts.erase(std::remove_if(gusts.begin(), gusts.end(),
			[](const Gust& g) { return g.t >= g.dur; }), gusts.end());
		gustTimer -= h;
		if (gustTimer <= 0.0f)
		{
			spawnGust(7.0f + 9.0f * frand());
			gustTimer = 1.0f + 2.2f * frand();
		}
		windNow = 0.0f;
		for (const auto& g : gusts)
		{
			windNow = std::max(windNow, g.peak * std::sin(3.14159f * g.t / g.dur));
		}

		// Verlet 積分
		const sgc::Vec3f gravity{0.0f, -2.2f, 0.0f};
		for (int j = 0; j <= kGrid; ++j)
		{
			for (int i = 0; i <= kGrid; ++i)
			{
				if (j == 0) { continue; } // 上端固定
				const int k = idx(i, j);
				const sgc::Vec3f p = pos[k];
				const sgc::Vec3f acc = gravity + windAt(p.x, p.y);
				pos[k] = p + (p - prev[k]) * 0.986f + acc * (h * h);
				prev[k] = p;
			}
		}
		satisfyConstraints();
	}

	void satisfyConstraints()
	{
		for (int iter = 0; iter < 3; ++iter)
		{
			for (int j = 0; j <= kGrid; ++j)
			{
				for (int i = 0; i <= kGrid; ++i)
				{
					if (i < kGrid) { relax(idx(i, j), idx(i + 1, j)); }
					if (j < kGrid) { relax(idx(i, j), idx(i, j + 1)); }
				}
			}
		}
	}

	void relax(int a, int b)
	{
		const sgc::Vec3f d = pos[b] - pos[a];
		const float len = std::sqrt(d.dot(d));
		if (len < 1e-6f) { return; }
		const float diff = (len - kRest) / len * 0.5f;
		const bool pinA = (a <= kGrid), pinB = (b <= kGrid); // j==0 行が固定
		const sgc::Vec3f corr = d * diff;
		if (!pinA) { pos[a] = pos[a] + corr * (pinB ? 2.0f : 1.0f); }
		if (!pinB) { pos[b] = pos[b] - corr * (pinA ? 2.0f : 1.0f); }
	}

	/// @brief 質点群から描画メッシュ（位置+法線）を構築する。
	void buildMesh(render::Mesh& out) const
	{
		std::vector<render::Vertex3D> verts(pos.size());
		for (int j = 0; j <= kGrid; ++j)
		{
			for (int i = 0; i <= kGrid; ++i)
			{
				const int k = idx(i, j);
				const sgc::Vec3f dx = pos[idx(std::min(i + 1, kGrid), j)]
				                    - pos[idx(std::max(i - 1, 0), j)];
				const sgc::Vec3f dy = pos[idx(i, std::min(j + 1, kGrid))]
				                    - pos[idx(i, std::max(j - 1, 0))];
				sgc::Vec3f n = dx.cross(dy);
				const float l = std::sqrt(n.dot(n));
				n = (l > 1e-6f) ? n * (1.0f / l) : sgc::Vec3f{0, 0, -1};
				if (n.z > 0) { n = n * -1.0f; } // カメラ(-z)側を向ける
				verts[k].position = pos[k];
				verts[k].normal = n;
			}
		}
		out.setVertices(std::move(verts));
		if (out.indices().empty())
		{
			std::vector<std::uint32_t> id;
			id.reserve(static_cast<std::size_t>(kGrid) * kGrid * 6);
			for (int j = 0; j < kGrid; ++j)
			{
				for (int i = 0; i < kGrid; ++i)
				{
					const auto a = static_cast<std::uint32_t>(idx(i, j));
					const auto b = a + 1, c = a + (kGrid + 1), d2 = c + 1;
					id.insert(id.end(), {a, c, b, b, c, d2});
				}
			}
			out.setIndices(std::move(id));
		}
	}

	/// @brief 段差の手前側 1px だけ残す薄線化（研究 frontSideThin と同方式）。
	[[nodiscard]] std::vector<float> thinFront(const render::GBuffer& g,
	                                           std::vector<float> c) const
	{
		using render::clampCoord;
		for (int y = 0; y < kRes; ++y)
		{
			for (int x = 0; x < kRes; ++x)
			{
				const std::size_t i = static_cast<std::size_t>(y * kRes + x);
				if (c[i] <= 0.0f) { continue; }
				const float own = g.readPixel(x, y).depth;
				float minN = own;
				minN = std::min(minN, g.readPixel(clampCoord(x - 1, kRes), y).depth);
				minN = std::min(minN, g.readPixel(clampCoord(x + 1, kRes), y).depth);
				minN = std::min(minN, g.readPixel(x, clampCoord(y - 1, kRes)).depth);
				minN = std::min(minN, g.readPixel(x, clampCoord(y + 1, kRes)).depth);
				if (own > minN + 0.01f) { c[i] = 0.0f; }
			}
		}
		return c;
	}

	/// @brief GBuffer からトゥーン色 + 輪郭線を 1 パネル分 fb へ合成する。
	void blitPanel(const render::GBuffer& g, const std::vector<float>& line, int xoff)
	{
		const sgc::Vec3f L = sgc::Vec3f{-0.6f, 0.4f, -0.7f}.normalized();
		for (int y = 0; y < kRes; ++y)
		{
			for (int x = 0; x < kRes; ++x)
			{
				const auto& px = g.readPixel(x, y);
				float r = 0.94f, gr = 0.94f, b = 0.96f; // 背景
				if (px.objectId != 0u)
				{
					const float d = std::max(0.0f, px.normal.dot(L));
					const float band = d > 0.7f ? 1.0f : (d > 0.42f ? 0.8f : 0.62f);
					r = 0.55f * band; gr = 0.68f * band; b = 0.92f * band;
				}
				const float l = std::min(1.0f, line[static_cast<std::size_t>(y * kRes + x)]);
				r *= (1 - l); gr *= (1 - l); b *= (1 - l);
				fb[static_cast<std::size_t>(y) * kFbW + xoff + x] = packRgb(r, gr, b);
			}
		}
	}

	// ── Game ライフサイクル ──────────────────────────
	void init()
	{
		resetCloth();
		pipe = std::make_unique<render::DeferredPipeline>();
		pipe->initialize(kRes, kRes, {16, 20.0f, 0.1f, 100.0f});
		fb.assign(static_cast<std::size_t>(kFbW) * kRes, 0xFF181818u); // パネル間の隙間は暗色
	}

	void update(mitiru::Input in, mitiru::Hud hud, float dt)
	{
		if (in.pressed(mitiru::Key::Escape)) { hud.quit(); }
		if (in.pressed(mitiru::Key::P)) { paused = !paused; }
		if (in.pressed(mitiru::Key::R)) { resetCloth(); }
		if (in.pressed(mitiru::Key::Space)) { spawnGust(16.0f + 10.0f * frand()); }

		if (!paused)
		{
			const float h = std::min(dt, 1.0f / 30.0f);
			stepSim(h * 0.5f);
			stepSim(h * 0.5f); // 2 substep で安定
			simTime += h;
		}

		// 起動 3 秒後に 1 度だけ自動スクショ（検証用、無害）
		if (!shotTaken && simTime > 3.0f) { hud.screenshot(); shotTaken = true; }

		renderPanels();
	}

	void renderPanels()
	{
		buildMesh(meshCur);

		render::Scene3D scene;
		render::Scene3D::RenderObject o;
		o.mesh = &meshCur;
		o.prevMesh = hasPrevMesh ? &meshPrev : nullptr; // per-vertex velocity
		o.material.diffuse = {0.55f, 0.68f, 0.92f, 1.0f};
		o.nodeId = 1;
		scene.addObject(o);
		scene.addLight(render::Light::directional({0.6f, -0.4f, 0.7f}));

		render::Camera3D cam;
		cam.setPosition({0.5f, 0.9f, -5.6f});
		cam.setTarget({0.0f, -0.4f, 0.0f});
		cam.setFov(1.0f);

		render::RenderTexture rt(kRes, kRes);
		pipe->render(scene, cam, rt);

		render::ContourParams cp;
		cp.normalThreshold = 0.18f;
		const std::vector<float> raw = thinFront(pipe->gBuffer(),
			render::detectContours(pipe->gBuffer(), cp));

		render::DropoutFillParams dfp;
		dfp.histThreshold = 0.3f;
		dfp.decay = 0.85f;
		const std::vector<float> filled = render::dropoutFill(pipe->gBuffer(),
			pipe->previousGBuffer(), raw, prevStable, dfp);
		prevStable = filled;

		render::ContourStylizeParams style;
		style.lineWidth = 0.5f;
		style.cutoff = 0.12f;
		blitPanel(pipe->gBuffer(), render::stylizeContour(raw, kRes, kRes, style), 0);
		blitPanel(pipe->gBuffer(), render::stylizeContour(filled, kRes, kRes, style), kRes + kGap);

		meshPrev = meshCur; // 次フレームの prevMesh
		hasPrevMesh = true;
	}

	void draw(mitiru::Screen& screen)
	{
		screen.fillScreen(sgc::Colorf{0.10f, 0.10f, 0.12f, 1.0f});

		// 2 パネルを 2 倍に拡大して blit（module ホストでも drawPixelGrid が効く）。
		const float scale = 2.0f;
		const sgc::Rectf dest{30.0f, 70.0f, kFbW * scale, kRes * scale};
		screen.drawPixelGrid(dest, fb.data(), kFbW, kRes);

		screen.drawTextInRect({30, 16, 860, 30},
			"windy_cloth — 動く布のシワ線: 左=生(チラつく) / 右=安定化(提案)",
			sgc::Colorf{1, 1, 1, 1}, 20.0f);
		screen.drawTextInRect({30, 44, 430, 22}, "RAW (無安定化)",
			sgc::Colorf{1.0f, 0.6f, 0.5f, 1}, 16.0f);
		screen.drawTextInRect({30 + (kRes + kGap) * scale, 44, 430, 22}, "STABILIZED (dropout-fill)",
			sgc::Colorf{0.5f, 1.0f, 0.6f, 1}, 16.0f);

		// 風 HUD
		const float barW = std::min(1.0f, windNow / 20.0f) * 300.0f;
		screen.drawRect({30, 70 + kRes * scale + 14, 300, 14}, sgc::Colorf{0.25f, 0.25f, 0.3f, 1});
		screen.drawRect({30, 70 + kRes * scale + 14, barW, 14}, sgc::Colorf{0.4f, 0.8f, 1.0f, 1});
		screen.drawTextInRect({340, 70 + kRes * scale + 10, 520, 22},
			"wind  |  Space=突風  P=一時停止  R=リセット  Esc=終了",
			sgc::Colorf{0.8f, 0.8f, 0.8f, 1}, 14.0f);
	}
};

MITIRU_GAME(ClothMemory)
