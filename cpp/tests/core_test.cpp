#include "wbc_core.h"
#include <gtest/gtest.h>
#include <cmath>
#include <limits>

TEST(Core, FeedbackSignAndClipping) {
  double state[]={.01,0}, gain[]={-4,-1.2}, bounds[]={-.12,.12}, command=0; int clipped=0;
  ASSERT_EQ(wbc_cop(state,0,gain,bounds,&command,&clipped),0);
  EXPECT_NEAR(command,.04,1e-14); EXPECT_EQ(clipped,0);
  state[0]=.3;
  ASSERT_EQ(wbc_cop(state,0,gain,bounds,&command,&clipped),0);
  EXPECT_DOUBLE_EQ(command,.12); EXPECT_EQ(clipped,1);
}
TEST(Core, InvalidInputsPreserveOutputs) {
  double state[]={0,0}, gain[]={-4,-1}, bounds[]={-.1,.1}, command=123; int clipped=9;
  EXPECT_EQ(wbc_cop(state,.2,gain,bounds,&command,&clipped),2);
  EXPECT_DOUBLE_EQ(command,123); EXPECT_EQ(clipped,9);
  state[0]=std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(wbc_cop(state,0,gain,bounds,&command,&clipped),1);
  EXPECT_EQ(wbc_cop(nullptr,0,gain,bounds,&command,&clipped),1);
}
TEST(Core, EquilibriumAndAnalyticGrowth) {
  double state[]={.04,0}, next[2];
  ASSERT_EQ(wbc_lipm_step(.75,9.81,.01,state,.04,next),0);
  EXPECT_NEAR(next[0],.04,1e-14); EXPECT_NEAR(next[1],0,1e-14);
  ASSERT_EQ(wbc_lipm_step(.75,9.81,.01,state,0,next),0);
  EXPECT_GT(next[0],state[0]); EXPECT_GT(next[1],0);
}
TEST(Core, OverflowAndInvalidTime) {
  double state[]={1,0}, next[]={123,456};
  EXPECT_EQ(wbc_lipm_step(.75,9.81,-1,state,0,next),1);
  EXPECT_EQ(wbc_lipm_step(.75,9.81,1000,state,0,next),3);
  EXPECT_DOUBLE_EQ(next[0],123); EXPECT_DOUBLE_EQ(next[1],456);
}
TEST(Core, ForwardKinematicsKnownPose) {
  double angles[]={std::acos(-1.)/2,0}, lengths[]={.4,.3}, out[16];
  ASSERT_EQ(wbc_planar_fk(angles,lengths,2,out),0);
  EXPECT_NEAR(out[3],0,1e-14); EXPECT_NEAR(out[7],.7,1e-14);
  EXPECT_NEAR(out[0],0,1e-14); EXPECT_NEAR(out[1],-1,1e-14);
  EXPECT_EQ(wbc_planar_fk(angles,lengths,0,out),1);
  lengths[1]=-1; EXPECT_EQ(wbc_planar_fk(angles,lengths,2,out),1);
}
TEST(Core, NonzeroReference) {
  double state[]={.03,0}, gain[]={-4,-1}, bounds[]={-.1,.1}, command; int clipped;
  ASSERT_EQ(wbc_cop(state,.03,gain,bounds,&command,&clipped),0);
  EXPECT_DOUBLE_EQ(command,.03); EXPECT_EQ(clipped,0);
}
