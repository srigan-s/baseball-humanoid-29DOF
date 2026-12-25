#include "wbc_runtime.h"
#include <gtest/gtest.h>
#include <future>
#include <limits>
#include <thread>

using namespace wbc;
using namespace std::chrono_literals;

namespace {
Joints filled(double v) {
  Joints values;
  values.fill(v);
  return values;
}
Stamp stamp(uint64_t i) { return {1,i,i*tick_ns}; }

TEST(MotorGate, HoldExpiresAndLatches) {
  MotorGate gate(filled(-2),filled(2));
  auto now = Clock::now();
  ControllerCommand command{stamp(0),filled(1),true,now};
  for (unsigned i=0; i<5; ++i) {
    EXPECT_EQ(gate.step(stamp(i),0,true,i ? nullptr : &command,now).fault,Fault::none);
    EXPECT_EQ(gate.output(),filled(1));
  }
  EXPECT_EQ(gate.step(stamp(5),0,true,nullptr,now).fault,Fault::expired);
  EXPECT_EQ(gate.output(),filled(0));
  EXPECT_EQ(gate.step(stamp(6),0,true,&command,now).fault,Fault::expired);
}

TEST(MotorGate, InvalidCommandsAndState) {
  auto now = Clock::now();
  auto check = [&](ControllerCommand c, Fault expected, bool contact=true, uint64_t sensor=21*tick_ns) {
    MotorGate gate(filled(-2),filled(2));
    EXPECT_EQ(gate.step(stamp(21),sensor,contact,&c,now).fault,expected);
    EXPECT_EQ(gate.output(),filled(0));
  };
  ControllerCommand good{stamp(21),filled(1),true,now};
  check(good,Fault::contact,false);
  check(good,Fault::stale_sensor,true,0);
  check({stamp(20),filled(1),true,now},Fault::version);
  check({stamp(21),filled(1),true,now-10ms},Fault::expired);
  check({stamp(21),filled(1),false,now},Fault::solver);
  check({stamp(21),filled(3),true,now},Fault::torque);
  check({stamp(21),filled(std::numeric_limits<double>::quiet_NaN()),true,now},Fault::torque);
}

TEST(MotorGate, IndependentWallTimeoutClockJumpAndShutdown) {
  auto now = Clock::now();
  ControllerCommand cmd{stamp(0),filled(1),true,now};
  for (auto fault : {Fault::expired,Fault::clock,Fault::shutdown}) {
    MotorGate gate(filled(-2),filled(2));
    ASSERT_EQ(gate.step(stamp(0),0,true,&cmd,now).fault, Fault::none);
    if (fault == Fault::shutdown) gate.shutdown();
    EXPECT_EQ(gate.step(stamp(fault == Fault::clock ? 2 : 1),0,true,nullptr,now+11ms).fault,fault);
    EXPECT_EQ(gate.output(),filled(0));
  }
}

TEST(Events, CapacityTimeoutDrainAndShutdown) {
  Events<int,2> queue;
  EXPECT_FALSE(queue.pop_until(Clock::now()+1ms));
  ASSERT_TRUE(queue.push(1));
  ASSERT_TRUE(queue.push(2));
  EXPECT_FALSE(queue.push(3));
  EXPECT_EQ(queue.pop_until(Clock::now()),1);
  queue.close();
  EXPECT_EQ(queue.pop_until(Clock::now()),2);
  EXPECT_FALSE(queue.push(4));
  Events<int,1> blocking;
  auto reader = std::async(std::launch::async,[&]{return blocking.pop_until(Clock::now()+2s);});
  blocking.close();
  EXPECT_EQ(reader.wait_for(500ms),std::future_status::ready);
  EXPECT_FALSE(reader.get());
}

TEST(Latest, ConcurrentSnapshotsAreCoherent) {
  Latest<RobotState> latest;
  EXPECT_FALSE(latest.read());
  std::thread writer([&] {
    for (unsigned i=0;i<5000;++i) {
      RobotState state{};
      state.stamp = stamp(i);
      state.position_rad.fill(i);
      latest.publish(state);
    }
  });
  auto reader = [&] {
    for (unsigned i=0;i<5000;++i)
      if (auto s=latest.read()) EXPECT_EQ(s->position_rad,filled(s->stamp.sequence));
  };
  std::thread second(reader);
  reader();
  second.join();
  writer.join();
  EXPECT_EQ(latest.read()->stamp.sequence,4999u);
}
}  // namespace
