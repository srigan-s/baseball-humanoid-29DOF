#include "wbc_runtime.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace wbc {
MotorGate::MotorGate(Joints lower, Joints upper) : lower_(lower), upper_(upper) {
  for (size_t i=0; i<lower.size(); ++i)
    if (!std::isfinite(lower[i]) || !std::isfinite(upper[i]) ||
        lower[i] >= 0 || upper[i] <= 0)
      throw std::invalid_argument("Expected finite torque bounds around zero");
}

void MotorGate::stop(Fault fault) {
  held_.torque_nm.fill(0);
  fault_ = fault;
}

ControllerStatus MotorGate::step(Stamp s, uint64_t sensor_ns, bool contact,
                                 const ControllerCommand* fresh, Clock::time_point now) {
  if (fault_ != Fault::none) return {s, fault_};
  if (previous_ && (s.epoch != previous_->epoch || s.sequence <= previous_->sequence ||
                    s.sequence-previous_->sequence != 1 || s.sim_ns <= previous_->sim_ns ||
                    s.sim_ns-previous_->sim_ns != tick_ns))
    stop(Fault::clock);
  else if (sensor_ns > s.sim_ns || s.sim_ns-sensor_ns > 20'000'000)
    stop(Fault::stale_sensor);
  else if (!contact) stop(Fault::contact);
  else if (fresh) {
    const auto& src = fresh->source;
    if (src.epoch != s.epoch || src.sequence != s.sequence || src.sim_ns != s.sim_ns)
      stop(Fault::version);
    else if (!fresh->solved) stop(Fault::solver);
    else if (fresh->started > now || now-fresh->started >= std::chrono::milliseconds(10))
      stop(Fault::expired);
    else {
      held_ = *fresh;
      issued_ = fresh->started;
      for (size_t i=0; i<lower_.size(); ++i) {
        double t = held_.torque_nm[i];
        if (!std::isfinite(t) || t < lower_[i] || t > upper_[i]) {
          stop(Fault::torque);
          break;
        }
      }
    }
  } else if (!previous_ || s.sim_ns-held_.source.sim_ns >= 5*tick_ns ||
             now < issued_ || now-issued_ >= std::chrono::milliseconds(10))
    stop(Fault::expired);
  previous_ = s;
  return {s, fault_};
}
}  // namespace wbc

extern "C" void* wbc_gate_create(const double* lower, const double* upper) {
  if (!lower || !upper) return nullptr;
  wbc::Joints lo, hi;
  std::copy_n(lower,29,lo.begin());
  std::copy_n(upper,29,hi.begin());
  try {
    return new wbc::MotorGate(lo,hi);
  } catch (const std::invalid_argument&) {
    return nullptr;
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

extern "C" void wbc_gate_destroy(void* handle) {
  delete static_cast<wbc::MotorGate*>(handle);
}

extern "C" int wbc_gate_step(void* handle, uint64_t tick, uint64_t sensor_ns,
                             int contact, const double* fresh, int solved,
                             double solve_seconds, double* output) {
  if (!handle || !output) return -1;
  auto& gate = *static_cast<wbc::MotorGate*>(handle);
  auto now = wbc::Clock::now();
  wbc::Stamp stamp{1,tick,tick*wbc::tick_ns};
  wbc::ControllerCommand cmd{stamp,{},solved == 1,now};
  if (fresh) {
    std::copy_n(fresh,29,cmd.torque_nm.begin());
    if (!std::isfinite(solve_seconds) || solve_seconds < 0 || solve_seconds >= .01)
      cmd.started -= std::chrono::milliseconds(10);
    else
      cmd.started -= std::chrono::duration_cast<wbc::Clock::duration>(
          std::chrono::duration<double>(solve_seconds));
  }
  auto status = gate.step(stamp,sensor_ns,contact == 1,fresh ? &cmd : nullptr,now);
  std::copy_n(gate.output().begin(),29,output);
  return static_cast<int>(status.fault);
}

extern "C" int wbc_com_task(double omega2, const double* position, const double* cop,
                            const double* lower, const double* upper, const double* bias,
                            const double* disturbance, double* output) {
  if (!position || !cop || !lower || !upper || !bias || !disturbance || !output ||
      !std::isfinite(omega2) || omega2 <= 0) return 1;
  double result[2];
  for (int i=0; i<2; ++i) {
    if (!std::isfinite(lower[i]) || !std::isfinite(upper[i]) || lower[i] >= upper[i] ||
        cop[i] < lower[i] || cop[i] > upper[i]) return 1;
    result[i] = omega2*(position[i]-cop[i])-bias[i]-disturbance[i];
    if (!std::isfinite(result[i])) return 1;
  }
  std::copy_n(result, 2, output);
  return 0;
}
