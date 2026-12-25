// Offline adapter for traces from benchmarks/runtime.py. No device I/O.
#include "wbc_runtime.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

using namespace wbc;

namespace {
struct Frame {
  Stamp stamp;
  uint64_t sensor_ns;
  bool contact, fresh;
  ControllerCommand command;
};

template<class T>
void read(std::istream& in, T& value) {
  if (!(in >> value)) throw std::runtime_error("Invalid or truncated runtime trace");
}

void report(const char* key, std::vector<double>& samples) {
  std::sort(samples.begin(),samples.end());
  std::cout << ",\"" << key << "\":[";
  for (int p : {50,95,99}) std::cout << samples[(samples.size()-1)*p/100] << ',';
  std::cout << samples.back() << ']';
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("Usage: wbc_runtime TRACE");
  std::ifstream input(argv[1]);
  size_t count;
  read(input,count);
  if (!count || count > 100000) throw std::runtime_error("Invalid tick count");
  Joints lower, upper;
  for (auto& v : lower) read(input,v);
  for (auto& v : upper) read(input,v);
  MotorGate gate(lower,upper);
  std::vector<Frame> frames(count);
  for (auto& f : frames) {
    auto& s = f.stamp;
    read(input,s.epoch); read(input,s.sequence); read(input,s.sim_ns);
    read(input,f.sensor_ns); read(input,f.contact); read(input,f.fresh);
    if (f.fresh) {
      auto& cmd = f.command;
      read(input,cmd.source.epoch); read(input,cmd.source.sequence);
      read(input,cmd.source.sim_ns); read(input,cmd.solved);
      for (auto& v : cmd.torque_nm) read(input,v);
    }
  }
  if (!(input >> std::ws).eof()) throw std::runtime_error("Unexpected trailing data");

  std::vector<double> compute, latency;
  compute.reserve(count); latency.reserve(count);
  Latest<ControllerStatus> latest;
  Events<ControllerStatus,64> telemetry;
  size_t consumed = 0;
  std::thread worker([&] {
    while (telemetry.pop_until(Clock::now()+std::chrono::seconds(10))) ++consumed;
  });
  const auto start = Clock::now();
  size_t misses = 0;
  bool overflow = false;
  for (auto& frame : frames) {
    const auto arrival = Clock::now();
    frame.command.started = arrival;
    const auto status = gate.step(frame.stamp,frame.sensor_ns,frame.contact,
                                  frame.fresh ? &frame.command : nullptr, arrival);
    const auto done = Clock::now();
    latest.publish(status);
    if (status.stamp.sequence%50 == 0) overflow = !telemetry.push(status);
    const auto end = Clock::now();
    compute.push_back(std::chrono::duration<double,std::micro>(done-arrival).count());
    latency.push_back(std::chrono::duration<double,std::micro>(end-arrival).count());
    if (latency.back() >= 2000.) ++misses;
    if (overflow || status.fault != Fault::none) break;
  }
  const double elapsed = std::chrono::duration<double>(Clock::now()-start).count();
  gate.shutdown();
  telemetry.close();
  worker.join();
  auto last = latest.read().value();
  if (overflow || last.fault != Fault::none) {
    std::cerr << "Stopped at tick " << last.stamp.sequence
              << " fault=" << static_cast<int>(last.fault) << " overflow=" << overflow << '\n';
    return 2;
  }
  std::cout << "{\"ticks\":" << count << ",\"telemetry_samples\":" << consumed
            << ",\"deadline_misses\":" << misses << ",\"ticks_per_s\":" << count/elapsed;
  report("gate_us_p50_p95_p99_max",compute);
  report("dispatch_us_p50_p95_p99_max",latency);
  std::cout << "}\n";
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
