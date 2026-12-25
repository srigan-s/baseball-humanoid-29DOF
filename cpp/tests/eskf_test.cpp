#include "wbc_eskf.h"
#include <gtest/gtest.h>
#include <array>
#include <cmath>

namespace {
struct Filter {
 std::array<double,27> state{};
 std::array<double,441> cov{};
 std::array<double,9> cfg{.0002,.003,.00002,.0002,.00002,.002,.002,16.27,.15};
 Filter(){state[2]=.79;state[6]=state[10]=state[14]=1;state[22]=.1;state[23]=.04;state[25]=-.1;state[26]=.04;
 for(int i=0;i<21;++i)cov[i*21+i]=1e-4;}
};
}
TEST(ESKF, StaticPredictionAndQuaternionMatrix) {
 Filter f;double gyro[3]={0,0,0},accel[3]={0,0,9.81};int trusted[2]={1,1};
 for(int i=0;i<500;++i)ASSERT_EQ(wbc_eskf_predict(f.state.data(),f.cov.data(),gyro,accel,.002,f.cfg.data(),trusted),0);
 EXPECT_NEAR(f.state[2],.79,1e-12);EXPECT_NEAR(f.state[5],0,1e-12);
 EXPECT_NEAR(f.state[6],1,1e-12);EXPECT_NEAR(f.state[10],1,1e-12);
 for(int i=0;i<21;++i){EXPECT_GE(f.cov[i*21+i],0);for(int j=0;j<21;++j)EXPECT_NEAR(f.cov[i*21+j],f.cov[j*21+i],1e-12);}
}
TEST(ESKF, ContactAcceptanceAndGating) {
 Filter f;double foot[3]={0,.1,-.75},extra[9]={},nis;
 EXPECT_EQ(wbc_eskf_contact(f.state.data(),f.cov.data(),foot,0,1,0,extra,f.cfg.data(),&nis),0);
 EXPECT_NEAR(nis,0,1e-12);
 auto before=f.state;
 foot[0]=10;
 EXPECT_EQ(wbc_eskf_contact(f.state.data(),f.cov.data(),foot,0,1,0,extra,f.cfg.data(),&nis),2);
 EXPECT_EQ(f.state,before);
 EXPECT_EQ(wbc_eskf_contact(f.state.data(),f.cov.data(),foot,0,0,0,extra,f.cfg.data(),&nis),2);
 EXPECT_EQ(wbc_eskf_contact(f.state.data(),f.cov.data(),foot,0,1,1,extra,f.cfg.data(),&nis),2);
}
TEST(ESKF, InvalidTimestepLeavesStateUntouched) {
 Filter f;auto before=f.state;double gyro[3]={},accel[3]={0,0,9.81};int contacts[2]={1,1};
 EXPECT_EQ(wbc_eskf_predict(f.state.data(),f.cov.data(),gyro,accel,-1,f.cfg.data(),contacts),1);
 EXPECT_EQ(f.state,before);
}
