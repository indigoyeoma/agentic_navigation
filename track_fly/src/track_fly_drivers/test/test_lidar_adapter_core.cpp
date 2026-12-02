// The native Livox adapter: core arithmetic, the pipeline's waiting rules, and CPU == CUDA.
// Parity with the Python adapter itself is checked from Python (src/track_fly/test/test_native_adapter.py).
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "track_fly_drivers/lidar_adapter_cuda.hpp"
#include "track_fly_drivers/lidar_adapter_pipeline.hpp"
#include "track_fly_drivers/livox_wire.hpp"

using namespace track_fly_drivers;
using namespace track_fly_drivers::lidar;

namespace {

Transform yaw(double rad, double x = 0., double y = 0., double z = 0.) {
  Transform t;
  t.t[0] = x; t.t[1] = y; t.t[2] = z;
  t.q[2] = std::sin(rad / 2);
  t.q[3] = std::cos(rad / 2);
  return t;
}

Layout livox_layout(std::size_t n) {
  Layout l;
  l.width = int64_t(n);
  l.height = 1;
  l.point_step = sizeof(CloudPoint);
  l.row_step = int64_t(n * sizeof(CloudPoint));
  for (const auto& f : kCloudFields) l.fields.push_back({f.name, f.offset, f.datatype, 1});
  return l;
}

// A scan like the MID-360's: n points over 100 ms from t0, about half of them no-return shots.
std::vector<CloudPoint> scan(std::size_t n, int64_t t0, unsigned seed = 1) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-12.f, 12.f);
  std::vector<CloudPoint> pts(n);
  for (std::size_t i = 0; i < n; ++i) {
    CloudPoint& p = pts[i];
    if (i % 2) p.x = p.y = p.z = 0.f;
    else { p.x = u(rng); p.y = u(rng); p.z = u(rng) / 6.f; }
    p.intensity = 10.f;
    p.tag = uint8_t(i % 64);
    p.line = uint8_t(i % 4);
    p.timestamp = double(t0 + int64_t(i) * 100'000'000 / int64_t(n));
  }
  return pts;
}

}  // namespace

TEST(Core, ComposeAppliesBThenA) {
  const Transform a = yaw(M_PI / 2, 1., 0., 0.), b = yaw(0., 0., 2., 0.);
  const Transform c = compose(a, b);
  const double p[3] = {1., 0., 0.};
  double ab[3], tmp[3], ref[3];
  apply(c, p, ab);
  apply(b, p, tmp);
  apply(a, tmp, ref);
  for (int k = 0; k < 3; ++k) EXPECT_NEAR(ab[k], ref[k], 1e-12);
  EXPECT_NEAR(ab[0], -1., 1e-12);     // (1, 2, 0) turned 90 deg -> (-2, 1, 0), plus (1, 0, 0)
  EXPECT_NEAR(ab[1], 1., 1e-12);
}

TEST(Core, PoseBufferInterpolatesAndRefuses) {
  PoseBuffer b;
  EXPECT_THROW(b.at(5), PoseNotYet);
  b.add(1'000'000'000, yaw(0., 0., 0., 0.));
  b.add(1'100'000'000, yaw(0., 1., 0., 0.));
  EXPECT_NEAR(b.at(1'050'000'000).t[0], .5, 1e-12);
  EXPECT_THROW(b.at(1'100'000'001), PoseNotYet);
  EXPECT_THROW(b.at(999'999'999), PoseUnavailable);
  EXPECT_THROW(b.add(1'100'000'000, yaw(0.)), InvalidInput);
  b.add(1'500'000'000, yaw(0., 2., 0., 0.));
  EXPECT_THROW(b.at(1'300'000'000), PoseUnavailable);       // 400 ms gap
  Transform bad = yaw(0.);
  bad.q[3] = 1.1;
  EXPECT_THROW(b.add(2'000'000'000, bad), InvalidInput);
}

TEST(Core, LayoutValidationMatchesThePython) {
  Layout l = livox_layout(10);
  EXPECT_NO_THROW(resolve_layout(l, 260));
  EXPECT_THROW(resolve_layout(l, 259), InvalidInput);
  Layout dup = l;
  dup.fields.push_back({"x", 4, kFloat32, 1});
  EXPECT_THROW(resolve_layout(dup, 260), InvalidInput);
  Layout overlap = l;
  overlap.fields[1].offset = 2;
  EXPECT_THROW(resolve_layout(overlap, 260), InvalidInput);
  Layout noz = l;
  noz.fields.erase(noz.fields.begin() + 2);
  EXPECT_THROW(resolve_layout(noz, 260), InvalidInput);
  const Accessors a = resolve_layout(l, 260);
  EXPECT_EQ(a.tag, 16);
  EXPECT_EQ(a.time, 18);
}

TEST(Core, KeepRule) {
  const float box[6] = {-.75f, .75f, -.75f, .75f, -.6f, .35f};
  const float lo = float(.3 * .3), hi = float(40. * 40.);
  EXPECT_FALSE(keep_point(0.f, 0.f, 0.f, 0, lo, hi, true, box, -1));        // no return
  EXPECT_FALSE(keep_point(.5f, 0.f, 0.f, 0, lo, hi, true, box, -1));        // the airframe
  EXPECT_TRUE(keep_point(.5f, 0.f, 0.f, 0, lo, hi, false, box, -1));
  EXPECT_FALSE(keep_point(.1f, 0.f, 0.f, 0, lo, hi, false, box, -1));       // blind zone
  EXPECT_FALSE(keep_point(50.f, 0.f, 0.f, 0, lo, hi, false, box, -1));
  EXPECT_FALSE(keep_point(NAN, 1.f, 1.f, 0, lo, hi, false, box, -1));
  EXPECT_FALSE(keep_point(2.f, 0.f, 0.f, 0b100000, lo, hi, false, box, 1)); // tag level 2 > 1
  EXPECT_TRUE(keep_point(2.f, 0.f, 0.f, 0b010101, lo, hi, false, box, 1));
}

TEST(Core, OffsetsBaseAbsoluteRelativeOrNone) {
  TimeExtremes t{100, true, 1e9, 1e9 + 99e6};
  EXPECT_EQ(*offsets_base(t, 1'000'000'000), 1e9);
  TimeExtremes rel{100, true, 0., 99e6};
  EXPECT_EQ(*offsets_base(rel, 1'000'000'000), 0.);
  TimeExtremes far{100, true, 5e9, 5e9 + 99e6};
  EXPECT_FALSE(offsets_base(far, 1'000'000'000));
  TimeExtremes bad{100, false, 1e9, 1e9};
  EXPECT_FALSE(offsets_base(bad, 1'000'000'000));
}

TEST(Core, SegmentsAreSearchsortedOnLinspace) {
  Plan p;
  p.count = 4;
  linspace(0., 20., 4, p.edges);
  EXPECT_EQ(segment_of(p, -1.), 0);
  EXPECT_EQ(segment_of(p, 0.), 0);
  EXPECT_EQ(segment_of(p, 4.999), 0);
  EXPECT_EQ(segment_of(p, 5.), 1);
  EXPECT_EQ(segment_of(p, 20.), 3);       // the last edge belongs to the last segment
  EXPECT_EQ(segment_of(p, 25.), 3);
}

TEST(Core, DeskewPlanAsksNewestFirstAndRoundsHalfToEven) {
  std::vector<int64_t> asked;
  const Plan p = deskew_plan(0., 99e6, 0., 1'000'000'000, [&](int64_t t) { asked.push_back(t); return yaw(0.); },
                             yaw(0.));
  ASSERT_EQ(p.count, 20);
  ASSERT_EQ(asked.size(), 20u);
  EXPECT_GT(asked.front(), asked.back());
  EXPECT_EQ(asked.back(), 1'000'000'000 + 2'475'000);
}

TEST(Core, GroundFindsTheLowestSubstantialLayer) {
  std::vector<float> xyz;
  std::mt19937 rng(3);
  std::normal_distribution<float> noise(0.f, .01f);
  for (int i = 0; i < 2000; ++i) {                          // floor at z = -1.2 around the sensor
    const float a = float(i) * .01f, r = 2.f + float(i % 50) * .2f;
    xyz.insert(xyz.end(), {r * std::cos(a), r * std::sin(a), -1.2f + noise(rng)});
  }
  for (int i = 0; i < 600; ++i) xyz.insert(xyz.end(), {3.f, float(i) * .001f, -.5f});   // a table top
  const double origin[3] = {0., 0., 0.};
  const auto g = estimate_ground(xyz.data(), xyz.size() / 3, origin);
  ASSERT_TRUE(g);
  EXPECT_NEAR(g->z_m, -1.2, .01);
  GroundTracker tr;
  tr.add(1'000'000'000, *g);
  EXPECT_THROW(tr.add(1'000'000'000, *g), InvalidInput);
  EXPECT_TRUE(tr.current(1'500'000'000));
  EXPECT_FALSE(tr.current(5'000'000'000));
}

TEST(Core, VoxelCloudIsOneMeanPointPerCube) {
  // three points in the cube [0, 0.2)^3, one in the cube below zero, one far away
  const std::vector<float> xyz = {0.01f, 0.02f, 0.03f, 0.11f, 0.12f, 0.13f, 0.19f, 0.19f, 0.19f,
                                  -0.01f, 0.05f, 0.05f, 10.f, 10.f, 10.f};
  std::vector<float> out;
  ASSERT_EQ(voxel_downsample(xyz, 0.2, out), 3u);
  // cube order: x index -1 first, then 0, then 50
  EXPECT_FLOAT_EQ(out[0], -0.01f);
  EXPECT_NEAR(out[3], (0.01 + 0.11 + 0.19) / 3., 1e-6);
  EXPECT_NEAR(out[5], (0.03 + 0.13 + 0.19) / 3., 1e-6);
  EXPECT_FLOAT_EQ(out[6], 10.f);
  std::vector<float> raw;
  EXPECT_EQ(voxel_downsample(xyz, 0., raw), 5u);            // 0: every point
  EXPECT_EQ(raw, xyz);
}

TEST(Pipeline, VoxelCloudOutGroundFromEveryPoint) {
  int64_t now = 2'000'150'000;
  PipelineConfig cfg;
  cfg.filter.use_box = false;
  cfg.voxel_m = 0.2;
  Pipeline pipe(cfg, std::make_unique<CpuBackend>(), [&] { return now; });
  std::size_t published = 0;
  pipe.set_sinks([&](const WorldCloud& c) { published = c.xyz->size() / 3; }, nullptr, nullptr);
  const auto pts = scan(20000, 2'000'000'000);
  const Layout l = livox_layout(pts.size());
  pipe.on_odometry(kWorldFrame, kBodyFrame, 1'900'000'000, yaw(0.));
  pipe.on_odometry(kWorldFrame, kBodyFrame, 2'200'000'000, yaw(0.));
  pipe.on_cloud("livox_frame", 2'000'000'000, l, reinterpret_cast<const uint8_t*>(pts.data()),
                pts.size() * sizeof(CloudPoint));
  EXPECT_GT(pipe.last_world_raw().size() / 3, 9990u);      // the kept returns (a few fall in the blind zone)
  EXPECT_EQ(published, pipe.last_world().size() / 3);
  EXPECT_LT(published, 10000u);
  EXPECT_GT(published, 1000u);
  EXPECT_NE(pipe.status_json().find("\"voxel_m\":0.2"), std::string::npos);
}

TEST(Core, VoxelWorldKeepsCubesSeenTwiceRecentlyAndNearby) {
  VoxelWorld w(0.2, 20., 10'000'000'000, 2);
  const double origin[3] = {0., 0., 0.};
  const std::vector<float> wall = {3.05f, 0.05f, 0.05f, 3.05f, 0.25f, 0.05f};     // two cubes
  const std::vector<float> stray = {5.05f, 5.05f, 0.05f};                         // seen once
  const std::vector<float> far = {30.f, 0.f, 0.f};                                // outside the sphere
  w.add(wall, 1'000'000'000, origin);
  w.add(stray, 1'100'000'000, origin);
  w.add(far, 1'200'000'000, origin);
  std::vector<float> c;
  EXPECT_EQ(w.centres(c), 0u);                             // nothing seen twice yet
  w.add(wall, 1'300'000'000, origin);
  ASSERT_EQ(w.centres(c), 2u);
  EXPECT_NEAR(c[0], 3.1, 1e-6);                            // cube centres
  EXPECT_NEAR(c[1], 0.1, 1e-6);
  EXPECT_NEAR(c[4], 0.3, 1e-6);
  EXPECT_EQ(w.size(), 3u);                                 // the far one was never kept
  w.add({}, 11'250'000'000, origin);                       // 10 s after the stray was seen: it is forgotten
  EXPECT_EQ(w.size(), 2u);
  const double moved[3] = {25., 0., 0.};                   // the vehicle flew on: the wall is 22 m behind
  w.add({}, 11'260'000'000, moved);
  EXPECT_EQ(w.size(), 0u);
}

TEST(Core, VoxelWorldWithTtlZeroIsTheLatestScanOnly) {
  VoxelWorld w(0.25, 25., 0, 1);
  const double origin[3] = {0., 0., 0.};
  std::vector<float> c;
  w.add({3.05f, 0.05f, 0.05f, 3.05f, 0.30f, 0.05f}, 1'000'000'000, origin);
  EXPECT_EQ(w.centres(c), 2u);                             // shown at once (min_hits 1)
  w.add({-2.05f, 1.05f, 0.05f}, 1'100'000'000, origin);   // the next scan sees something else
  ASSERT_EQ(w.centres(c), 1u);                             // only it: the first scan's cubes are gone
  EXPECT_NEAR(c[0], -2.125, 1e-6);
}

TEST(Pipeline, VoxelWorldIsPublishedAtItsRate) {
  int64_t now = 2'000'150'000;
  PipelineConfig cfg;
  cfg.filter.use_box = false;
  cfg.world_radius_m = 20.;
  cfg.world_hz = 2.;
  Pipeline pipe(cfg, std::make_unique<CpuBackend>(), [&] { return now; });
  std::vector<std::size_t> shown;
  pipe.set_world_sink([&](int64_t, const std::vector<float>& c) { shown.push_back(c.size() / 3); });
  pipe.set_sinks(nullptr, nullptr, nullptr);
  const auto pts = scan(4000, 0);
  const Layout l = livox_layout(pts.size());
  for (int k = 0; k < 6; ++k) {                            // six scans, 100 ms apart, of the same scene
    const int64_t t = 2'000'000'000 + int64_t(k) * 100'000'000;
    auto p = pts;
    for (std::size_t i = 0; i < p.size(); ++i) p[i].timestamp = double(t + int64_t(i) * 25'000);
    now = t + 150'000'000;
    pipe.on_odometry(kWorldFrame, kBodyFrame, t - 100'000'000, yaw(0.));
    pipe.on_odometry(kWorldFrame, kBodyFrame, t + 200'000'000, yaw(0.));
    pipe.on_cloud("livox_frame", t, l, reinterpret_cast<const uint8_t*>(p.data()), p.size() * sizeof(CloudPoint));
  }
  ASSERT_EQ(shown.size(), 2u);                             // 2 Hz over 0.5 s of scans: the first, and 0.5 s later
  EXPECT_EQ(shown[0], 0u);                                 // one scan: no cube seen twice yet
  EXPECT_GT(shown[1], 500u);
  EXPECT_NE(pipe.status_json().find("\"world_voxels\""), std::string::npos);
}

TEST(Pipeline, WaitsForThePoseThenDeskews) {
  int64_t now = 2'000'150'000;
  PipelineConfig cfg;
  cfg.filter.use_box = false;
  Pipeline pipe(cfg, std::make_unique<CpuBackend>(), [&] { return now; });
  int clouds = 0;
  pipe.set_sinks([&](const WorldCloud&) { ++clouds; }, nullptr, nullptr);
  const auto pts = scan(2000, 2'000'000'000);
  const Layout l = livox_layout(pts.size());
  pipe.on_odometry(kWorldFrame, kBodyFrame, 1'990'000'000, yaw(0.));
  pipe.on_cloud("livox_frame", 2'000'000'000, l, reinterpret_cast<const uint8_t*>(pts.data()),
                pts.size() * sizeof(CloudPoint));
  EXPECT_EQ(clouds, 0);                                     // the scan's poses have not arrived
  pipe.on_odometry(kWorldFrame, kBodyFrame, 2'060'000'000, yaw(.1));
  EXPECT_EQ(clouds, 0);                                     // the middle has, the end has not: still waiting
  pipe.on_odometry(kWorldFrame, kBodyFrame, 2'110'000'000, yaw(.2));
  EXPECT_EQ(clouds, 1);
  EXPECT_EQ(pipe.last_segments(), 20);
  EXPECT_EQ(pipe.last_world().size() / 3, 1000u);
}

TEST(Pipeline, RejectsAnotherFrameAndKeepsTheWaitingCloud) {
  int64_t now = 2'000'150'000;
  PipelineConfig cfg;
  Pipeline pipe(cfg, std::make_unique<CpuBackend>(), [&] { return now; });
  int clouds = 0;
  pipe.set_sinks([&](const WorldCloud&) { ++clouds; }, nullptr, nullptr);
  const auto pts = scan(1000, 2'000'000'000);
  const Layout l = livox_layout(pts.size());
  const auto* bytes = reinterpret_cast<const uint8_t*>(pts.data());
  pipe.on_cloud("livox_frame", 2'000'000'000, l, bytes, pts.size() * sizeof(CloudPoint));
  pipe.on_cloud("other_frame", 2'000'000'000, l, bytes, pts.size() * sizeof(CloudPoint));
  pipe.on_odometry(kWorldFrame, kBodyFrame, 1'900'000'000, yaw(0.));
  pipe.on_odometry(kWorldFrame, kBodyFrame, 2'200'000'000, yaw(0.));
  EXPECT_EQ(clouds, 1);
  EXPECT_NE(pipe.status_json().find("\"rejected\":1"), std::string::npos);
}

namespace {
// A CPU backend that takes a set extra time per scan.
class SlowCpu : public CpuBackend {
 public:
  explicit SlowCpu(const char* name, double& extra_ms) : name_(name), extra_ms_(extra_ms) {}
  const char* name() const override { return name_; }
  void transform(const Plan& plan, std::vector<float>& out) override {
    CpuBackend::transform(plan, out);
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(int64_t(extra_ms_ * 1000));
    while (std::chrono::steady_clock::now() < until) {
    }
  }
 private:
  const char* name_;
  double& extra_ms_;
};
}  // namespace

TEST(Backends, AutoTakesTheFasterAndNoticesWhenThatChanges) {
  double cpu_extra = 1., gpu_extra = .1;
  AutoBackend a(std::make_unique<SlowCpu>("cpu", cpu_extra), std::make_unique<SlowCpu>("cuda", gpu_extra), 10);
  const auto pts = scan(200, 2'000'000'000);
  const Layout l = livox_layout(pts.size());
  const Accessors acc = resolve_layout(l, pts.size() * sizeof(CloudPoint));
  std::vector<float> out;
  auto run = [&](int scans) {
    int gpu = 0;
    for (int i = 0; i < scans; ++i) {
      a.prepare(reinterpret_cast<const uint8_t*>(pts.data()), pts.size() * sizeof(CloudPoint), acc, Filter(), true);
      gpu += std::string(a.name()) == "cuda";
      a.transform(single_plan(yaw(0.)), out);
    }
    return gpu;
  };
  EXPECT_GE(run(40), 34);              // the GPU, apart from the probes of the CPU
  gpu_extra = 5.;                      // the GPU becomes busy (a VLM): the next probe finds it slow
  run(20);
  EXPECT_LE(run(40), 6);               // now the CPU, probing the GPU now and then
  gpu_extra = .1;                      // free again
  run(40);
  EXPECT_GE(run(40), 34);
  EXPECT_GE(a.switches(), 2);
}

TEST(Backends, CudaGivesTheCpuCloud) {
  CudaInfo info;
  auto cuda = make_cuda_backend(info);
  if (!cuda) GTEST_SKIP() << "no CUDA: " << info.error;
  CpuBackend cpu;
  for (std::size_t n : {std::size_t(0), std::size_t(1), std::size_t(257), std::size_t(19968), std::size_t(60000)}) {
    const auto pts = scan(n, 2'000'000'000, unsigned(n));
    const Layout l = livox_layout(n);
    const Accessors a = resolve_layout(l, n * sizeof(CloudPoint));
    Filter f;
    f.max_tag_level = 1;
    const auto* bytes = reinterpret_cast<const uint8_t*>(pts.data());
    const Prepared pc = cpu.prepare(bytes, n * sizeof(CloudPoint), a, f, true);
    const Prepared pg = cuda->prepare(bytes, n * sizeof(CloudPoint), a, f, true);
    ASSERT_EQ(pc.kept, pg.kept) << n;
    EXPECT_EQ(pc.returns, pg.returns);
    EXPECT_EQ(pc.times.min, pg.times.min);
    EXPECT_EQ(pc.times.max, pg.times.max);
    Plan plan = pc.kept ? deskew_plan(pc.times.min - 2e9, pc.times.max - 2e9, 2e9, 2'000'000'000,
                                      [](int64_t t) { return yaw(double(t % 1'000'000'000) * 1e-9, 1., 2., 3.); },
                                      yaw(.3, .1, 0., -.1))
                        : single_plan(yaw(0.));
    std::vector<float> wc, wg;
    cpu.transform(plan, wc);
    cuda->transform(plan, wg);
    ASSERT_EQ(wc.size(), wg.size());
    for (std::size_t i = 0; i < wc.size(); ++i) ASSERT_EQ(wc[i], wg[i]) << "n " << n << " value " << i;
  }
}
