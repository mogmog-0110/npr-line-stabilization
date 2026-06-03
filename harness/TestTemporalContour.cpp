/// @file TestTemporalContour.cpp
/// @brief NPR 輪郭線の時間的一貫性 研究ハーネス (M2/M3)
/// @details チラつき指標・合成シーン・提案手法を実装し、
///          baseline(B0, 毎フレーム独立) vs proposed(P, velocity reproject + objectId gate
///          + EMA) の before/after を計測する。CPU ソフトウェア deferred (GBuffer) のみで
///          完結し、運動が解析的に既知なので velocity / objectId を正確に書ける。
///
/// これは「エンジン機能」ではなく「研究コード」。安定化アルゴリズムと指標は本ファイル内の
/// ローカル実装。手法が固まったらエンジンへ昇格させる。

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

#include <sgc/math/Vec2.hpp>
#include <sgc/math/Vec3.hpp>

#include <mitiru/render/ContourDetect.hpp>
#include <mitiru/render/GBuffer.hpp>
#include <mitiru/render/TemporalContour.hpp>

using namespace mitiru::render;

namespace
{

// ───────────────────────── 合成シーン生成 ─────────────────────────

/// @brief 背景で GBuffer を初期化する (奥・静止・objectId=0)。
void fillBackground(GBuffer& g)
{
	GBufferPixel bg;
	bg.depth = 1.0f;
	bg.normal = sgc::Vec3f{0.0f, 0.0f, -1.0f};
	bg.objectId = 0;
	bg.velocity = sgc::Vec2f{0.0f, 0.0f};
	for (int y = 0; y < g.height(); ++y)
	{
		for (int x = 0; x < g.width(); ++x)
		{
			g.writePixel(x, y, bg);
		}
	}
}

/// @brief 円盤シルエットをハードラスタライズする (手前・objectId 付き・既知 velocity)。
/// @param vel このフレームの screen-space 運動 (前→現)。src = p - vel で前フレーム対応。
void rasterizeDisc(GBuffer& g, float cx, float cy, float r, float depth,
                   std::uint32_t objectId, sgc::Vec2f vel)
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
			px.depth = depth;
			px.normal = sgc::Vec3f{0.0f, 0.0f, -1.0f};
			px.objectId = objectId;
			px.velocity = vel;
			g.writePixel(x, y, px);
		}
	}
}

// ───────────────────────── reproject / サンプル ─────────────────────────

/// @brief クランプ付き bilinear サンプル (row-major float マップ)。
[[nodiscard]] float bilinear(const std::vector<float>& f, int w, int h,
                             float fx, float fy) noexcept
{
	const int x0 = clampCoord(static_cast<int>(std::floor(fx)), w);
	const int y0 = clampCoord(static_cast<int>(std::floor(fy)), h);
	const int x1 = clampCoord(x0 + 1, w);
	const int y1 = clampCoord(y0 + 1, h);
	const float tx = fx - std::floor(fx);
	const float ty = fy - std::floor(fy);

	const float a = f[static_cast<std::size_t>(y0 * w + x0)];
	const float b = f[static_cast<std::size_t>(y0 * w + x1)];
	const float c = f[static_cast<std::size_t>(y1 * w + x0)];
	const float d = f[static_cast<std::size_t>(y1 * w + x1)];
	return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

/// @brief 画素 p の前フレーム対応位置が有効か (画面内 かつ objectId 一致)。
/// @param useObjId false にすると objectId gate を無効化 (ablation 用)。
[[nodiscard]] bool correspondenceValid(const GBuffer& g, int x, int y,
                                       const std::vector<std::uint32_t>& prevObjId,
                                       bool useObjId) noexcept
{
	const GBufferPixel& c = g.readPixel(x, y);
	const float sx = static_cast<float>(x) - c.velocity.x;
	const float sy = static_cast<float>(y) - c.velocity.y;
	const int w = g.width(), h = g.height();
	if (sx < 0 || sx > w - 1 || sy < 0 || sy > h - 1) { return false; }
	if (!useObjId) { return true; }

	const int ix = clampCoord(static_cast<int>(std::lround(sx)), w);
	const int iy = clampCoord(static_cast<int>(std::lround(sy)), h);
	return prevObjId[static_cast<std::size_t>(iy * w + ix)] == c.objectId;
}

// ───────────────────────── 指標 ─────────────────────────

/// @brief 現フレーム objectId を平坦配列に取り出す (履歴保持用)。
[[nodiscard]] std::vector<std::uint32_t> extractObjId(const GBuffer& g)
{
	const int w = g.width(), h = g.height();
	std::vector<std::uint32_t> out(static_cast<std::size_t>(w) * h, 0);
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			out[static_cast<std::size_t>(y * w + x)] = g.readPixel(x, y).objectId;
		}
	}
	return out;
}

/// @brief Contour Accuracy Error: 安定化結果と真値(raw)の平均絶対差 (全画素)。
/// @details disocclusion で誤った履歴をブレンドすると raw から乖離 (ghost)。小さいほど忠実。
///          ghost は時間的には持続して TCF には現れにくいので、accuracy で測る。
[[nodiscard]] double accuracyError(const std::vector<float>& stable,
                                   const std::vector<float>& raw)
{
	double sum = 0.0;
	for (std::size_t i = 0; i < raw.size(); ++i)
	{
		sum += std::abs(stable[i] - raw[i]);
	}
	return raw.empty() ? 0.0 : sum / static_cast<double>(raw.size());
}

/// @brief Temporal Contour Flicker: reproject 残差の平均 (valid 画素のみ)。
/// @details TCF = mean | sig_t(p) - sig_{t-1}(p - vel_t(p)) |。運動は reproject で相殺され、
///          残差＝真のチラつき。小さいほど安定。
[[nodiscard]] double temporalFlicker(const GBuffer& g, const std::vector<float>& sigCur,
                                     const std::vector<float>& sigPrev,
                                     const std::vector<std::uint32_t>& prevObjId,
                                     bool useObjId)
{
	const int w = g.width(), h = g.height();
	double sum = 0.0;
	std::size_t n = 0;
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			if (!correspondenceValid(g, x, y, prevObjId, useObjId)) { continue; }
			const GBufferPixel& c = g.readPixel(x, y);
			const float warped = bilinear(sigPrev, w, h,
				static_cast<float>(x) - c.velocity.x,
				static_cast<float>(y) - c.velocity.y);
			sum += std::abs(sigCur[static_cast<std::size_t>(y * w + x)] - warped);
			++n;
		}
	}
	return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

// 提案手法 は `mitiru::render::TemporalContourStabilizer` にある。
// ここでは重複実装を持たず、エンジン API をそのまま計測に使う（重複実装を残さない）。
// ablation は TemporalContourParams の useVelocity / useObjId / useHysteresis で行う。

} // namespace

// ════════════════════════════ テスト ════════════════════════════

TEST_CASE("TemporalContour: S1 平行移動シルエットで proposed が baseline より flicker 低減",
          "[contour][temporal][research]")
{
	// Arrange: 320x180, 円盤が右へ 0.7px/frame で平行移動。velocity は解析的に既知。
	constexpr int W = 320, H = 180;
	constexpr float kDx = 0.7f, kR = 40.0f;
	constexpr int kFrames = 16;
	const ContourParams cp; // 既定しきい値

	std::vector<float> rawPrev, propPrev;
	std::vector<std::uint32_t> objIdPrev;
	GBuffer prevG;
	TemporalContourStabilizer stab;
	double sumB0 = 0.0, sumP = 0.0;
	int measured = 0;

	// Act: フレームを進めながら TCF を baseline / proposed で計測。
	for (int f = 0; f < kFrames; ++f)
	{
		GBuffer g;
		g.initialize(W, H);
		g.clear();
		fillBackground(g);
		const float cx = 80.0f + kDx * static_cast<float>(f);
		rasterizeDisc(g, cx, 90.0f, kR, 0.5f, /*objectId*/ 1, sgc::Vec2f{kDx, 0.0f});

		const std::vector<float> raw = detectContours(g, cp);
		const std::vector<float> prop = stab.stabilize(g, prevG, raw, propPrev, TemporalContourParams{});

		if (f > 0)
		{
			sumB0 += temporalFlicker(g, raw, rawPrev, objIdPrev, true);
			sumP += temporalFlicker(g, prop, propPrev, objIdPrev, true);
			++measured;
		}

		rawPrev = raw;
		propPrev = prop;
		objIdPrev = extractObjId(g);
		prevG = g;
	}

	const double tcfB0 = sumB0 / measured;
	const double tcfP = sumP / measured;
	const double improvement = (tcfB0 - tcfP) / tcfB0;

	// 研究図用の数値を出力 (CTest --output-on-failure / -V で確認)。
	UNSCOPED_INFO("S1 TCF baseline(B0) = " << tcfB0);
	UNSCOPED_INFO("S1 TCF proposed(P)  = " << tcfP);
	UNSCOPED_INFO("S1 improvement      = " << (improvement * 100.0) << " %");

	// Assert: 提案が baseline よりチラつきを減らす (改善方向)。
	REQUIRE(tcfB0 > 0.0);          // ベースラインに測れるチラつきが在る
	REQUIRE(tcfP < tcfB0);         // proposed は改善している
	CHECK(improvement >= 0.30);    // 暫定目標（暫定目標 50% に対しまず 30% を硬性に）
}

TEST_CASE("TemporalContour: S4 disocclusion で objectId gate が ghost を抑える (ablation)",
          "[contour][temporal][research]")
{
	// Arrange: 静止する大円盤 B(奥) の上を、前景の小円盤 A(手前) が右へ移動して
	// B の左側を露出させる。露出画素は前フレーム A(objectId 1)→現 B(objectId 2)。
	// objectId gate 無しだと A の輪郭履歴を誤ってブレンドし trailing ghost が出る。
	constexpr int W = 320, H = 180;
	constexpr float kRb = 70.0f, kRa = 28.0f, kDx = 2.0f;
	constexpr int kFrames = 16;
	const ContourParams cp;

	std::vector<float> propPrevOn, propPrevOff;
	std::vector<std::uint32_t> objIdPrev;
	GBuffer prevG;
	TemporalContourStabilizer stab;
	double sumErrOn = 0.0, sumErrOff = 0.0;
	int measured = 0;

	// Act
	for (int f = 0; f < kFrames; ++f)
	{
		GBuffer g;
		g.initialize(W, H);
		g.clear();
		fillBackground(g);
		rasterizeDisc(g, 160.0f, 90.0f, kRb, 0.7f, /*B 奥・静止*/ 2, sgc::Vec2f{0.0f, 0.0f});
		const float ax = 120.0f + kDx * static_cast<float>(f); // A は B 内を右進
		rasterizeDisc(g, ax, 90.0f, kRa, 0.3f, /*A 手前・移動*/ 1, sgc::Vec2f{kDx, 0.0f});

		const std::vector<float> raw = detectContours(g, cp);
		TemporalContourParams gateOn; // 既定 = 全部 ON
		TemporalContourParams gateOff; gateOff.useObjId = false;
		const std::vector<float> propOn = stab.stabilize(g, prevG, raw, propPrevOn, gateOn);
		const std::vector<float> propOff = stab.stabilize(g, prevG, raw, propPrevOff, gateOff);

		if (f > 0)
		{
			// ghost は raw からの乖離として現れる → accuracy で測る。
			sumErrOn += accuracyError(propOn, raw);
			sumErrOff += accuracyError(propOff, raw);
			++measured;
		}

		propPrevOn = propOn;
		propPrevOff = propOff;
		objIdPrev = extractObjId(g);
		prevG = g;
	}

	const double errOn = sumErrOn / measured;
	const double errOff = sumErrOff / measured;
	const double reduction = (errOff - errOn) / errOff;

	UNSCOPED_INFO("S4 accuracy err objectId-gate ON  = " << errOn);
	UNSCOPED_INFO("S4 accuracy err objectId-gate OFF = " << errOff);
	UNSCOPED_INFO("S4 ghost reduction by gate        = " << (reduction * 100.0) << " %");

	// Assert: objectId gate 有りの方が真値に忠実 (ghost が少ない)。
	REQUIRE(errOff > 0.0);
	REQUIRE(errOn < errOff);
}

TEST_CASE("TemporalContour: S1 velocity ablation — velocity を切ると安定化が真値から乖離",
          "[contour][temporal][research]")
{
	// Arrange: S1 と同じ平行移動シルエット。velocity ON/OFF で accuracy を比較。
	// velocity OFF だと履歴が動かず、移動エッジに古い同一画素履歴が混ざって smear/ghost。
	constexpr int W = 320, H = 180;
	constexpr float kDx = 0.7f, kR = 40.0f;
	constexpr int kFrames = 16;
	const ContourParams cp;

	std::vector<float> prevVelOn, prevVelOff;
	std::vector<std::uint32_t> objIdPrev;
	GBuffer prevG;
	TemporalContourStabilizer stab;
	double sumErrOn = 0.0, sumErrOff = 0.0;
	int measured = 0;

	TemporalContourParams velOn;  // 既定 = velocity ON
	TemporalContourParams velOff; velOff.useVelocity = false;

	// Act
	for (int f = 0; f < kFrames; ++f)
	{
		GBuffer g;
		g.initialize(W, H);
		g.clear();
		fillBackground(g);
		const float cx = 80.0f + kDx * static_cast<float>(f);
		rasterizeDisc(g, cx, 90.0f, kR, 0.5f, 1, sgc::Vec2f{kDx, 0.0f});

		const std::vector<float> raw = detectContours(g, cp);
		const std::vector<float> sOn = stab.stabilize(g, prevG, raw, prevVelOn, velOn);
		const std::vector<float> sOff = stab.stabilize(g, prevG, raw, prevVelOff, velOff);

		if (f > 0)
		{
			sumErrOn += accuracyError(sOn, raw);
			sumErrOff += accuracyError(sOff, raw);
			++measured;
		}

		prevVelOn = sOn;
		prevVelOff = sOff;
		objIdPrev = extractObjId(g);
		prevG = g;
	}

	const double errOn = sumErrOn / measured;
	const double errOff = sumErrOff / measured;
	const double penalty = (errOff - errOn) / errOn; // velocity を切った時の悪化率

	UNSCOPED_INFO("S1 accuracy err velocity ON  = " << errOn);
	UNSCOPED_INFO("S1 accuracy err velocity OFF = " << errOff);
	UNSCOPED_INFO("S1 penalty from dropping velocity = " << (penalty * 100.0) << " %");

	// Assert: velocity reproject 有りの方が真値に忠実 (smear が少ない)。
	REQUIRE(errOn < errOff);
}
