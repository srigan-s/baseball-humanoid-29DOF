#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>

namespace wbc {
using Joints = std::array<double, 29>;
using Vector3 = std::array<double, 3>;
using Clock = std::chrono::steady_clock;
constexpr uint64_t tick_ns = 2'000'000;

struct Stamp {
  uint64_t epoch, sequence, sim_ns;
};

struct SensorSample {
  Stamp stamp;
  Vector3 gyro_rad_s, specific_force_m_s2;  // pelvis IMU
  Joints position_rad, velocity_rad_s;
  std::array<double, 2> normal_load_n;
};

struct RobotState {
  Stamp stamp;
  Vector3 position_m, velocity_m_s;  // local world
  std::array<double, 4> world_from_pelvis_wxyz;
  Joints position_rad, velocity_rad_s;
  bool double_support;
};

struct ControllerCommand {
  Stamp source;
  Joints torque_nm;
  bool solved;
  Clock::time_point started;
};

enum class Fault { none, shutdown, clock, stale_sensor, contact, version, expired, solver, torque };
struct ControllerStatus {
  Stamp stamp;
  Fault fault;
};

struct TrajectoryGoal {
  Stamp stamp;
  enum class Arm { left, right, both } arm;
  std::array<Vector3, 2> world_position_m;
  std::array<std::array<double, 4>, 2> world_from_hand_wxyz;
  double duration_s, tolerance_m, tolerance_rad;
};

// One motor-loop owner. Failures latch until a fresh runtime is constructed.
class MotorGate {
 public:
  MotorGate(Joints lower, Joints upper);
  ControllerStatus step(Stamp state, uint64_t oldest_sensor_ns, bool contact,
                        const ControllerCommand* fresh, Clock::time_point now);
  void shutdown() { stop(Fault::shutdown); }
  const Joints& output() const { return held_.torque_nm; }

 private:
  void stop(Fault fault);
  Joints lower_, upper_;
  ControllerCommand held_{};
  std::optional<Stamp> previous_;
  Clock::time_point issued_{};
  Fault fault_ = Fault::none;
};

// Fixed-capacity FIFO for events. A rejected push leaves queued events intact.
template<class T, size_t N>
class Events {
  static_assert(N > 0);
  std::mutex mutex_;
  std::condition_variable ready_;
  std::array<T,N> items_{};
  size_t head_ = 0, count_ = 0;
  bool closed_ = false;
 public:
  bool push(const T& item) {
    std::lock_guard lock(mutex_);
    if (closed_ || count_ == N) return false;
    items_[(head_+count_)%N] = item;
    ++count_;
    ready_.notify_one();
    return true;
  }
  std::optional<T> pop_until(Clock::time_point deadline) {
    std::unique_lock lock(mutex_);
    ready_.wait_until(lock, deadline, [&]{ return count_ || closed_; });
    if (!count_) return std::nullopt;
    T item = items_[head_];
    head_ = (head_+1)%N;
    --count_;
    return item;
  }
  void close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    ready_.notify_all();
  }
};

template<class T>
class Latest {
  std::mutex mutex_;
  std::optional<T> value_;
 public:
  void publish(const T& item) {
    std::lock_guard lock(mutex_);
    value_ = item;
  }
  std::optional<T> read() {
    std::lock_guard lock(mutex_);
    return value_;
  }
};
}  // namespace wbc

// XY arrays in world coordinates. Returns zero only for a bounded, finite task.
extern "C" int wbc_com_task(double omega2, const double* position, const double* cop,
                            const double* lower, const double* upper, const double* bias,
                            const double* disturbance, double* output);

extern "C" void* wbc_gate_create(const double* lower, const double* upper);
extern "C" void wbc_gate_destroy(void* handle);
extern "C" int wbc_gate_step(void* handle, uint64_t tick, uint64_t sensor_ns,
                             int contact, const double* fresh, int solved,
                             double solve_seconds, double* output);
