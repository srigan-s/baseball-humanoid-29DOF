#include "wbc_core.h"
#include <Eigen/Core>
#include <algorithm>
#include <cmath>

extern "C" int wbc_abi_version() { return 1; }
extern "C" int wbc_cop(const double* state, double reference, const double* gain,
                        const double* bounds, double* command, int* saturated) {
  if (!state || !gain || !bounds || !command || !saturated || !std::isfinite(reference)) return 1;
  for (int i=0; i<2; ++i)
    if (!std::isfinite(state[i]) || !std::isfinite(gain[i]) || !std::isfinite(bounds[i])) return 1;
  if (bounds[0]>=bounds[1]) return 1;
  if (reference<bounds[0] || reference>bounds[1]) return 2;
  const Eigen::Vector2d error(state[0]-reference, state[1]);
  const Eigen::Map<const Eigen::Vector2d> k(gain);
  const double requested=reference-k.dot(error);
  if (!std::isfinite(requested)) return 3;
  const double value=std::clamp(requested,bounds[0],bounds[1]);
  *command=value; *saturated=(value!=requested);
  return 0;
}
extern "C" int wbc_lipm_step(double height, double gravity, double dt,
                              const double* state, double cop, double* next) {
  if (!state || !next || !std::isfinite(height) || !std::isfinite(gravity) ||
      !std::isfinite(dt) || !std::isfinite(cop) || height<=0 || gravity<=0 || dt<=0 ||
      !std::isfinite(state[0]) || !std::isfinite(state[1])) return 1;
  const double omega=std::sqrt(gravity/height);
  const double c=std::cosh(omega*dt), s=std::sinh(omega*dt);
  const double x=cop+c*(state[0]-cop)+s/omega*state[1];
  const double v=omega*s*(state[0]-cop)+c*state[1];
  if (!std::isfinite(x) || !std::isfinite(v)) return 3;
  next[0]=x; next[1]=v;
  return 0;
}
extern "C" int wbc_planar_fk(const double* angles, const double* lengths,
                              int count, double* output) {
  if (!angles || !lengths || !output || count<1 || count>64) return 1;
  Eigen::Matrix4d transform=Eigen::Matrix4d::Identity();
  for (int i=0; i<count; ++i) {
    if (!std::isfinite(angles[i]) || !std::isfinite(lengths[i]) || lengths[i]<=0) return 1;
    const double c=std::cos(angles[i]), s=std::sin(angles[i]);
    Eigen::Matrix4d link=Eigen::Matrix4d::Identity();
    link(0,0)=c; link(0,1)=-s; link(1,0)=s; link(1,1)=c;
    link(0,3)=c*lengths[i]; link(1,3)=s*lengths[i];
    transform=(transform*link).eval();
  }
  if (!transform.allFinite()) return 3;
  Eigen::Map<Eigen::Matrix<double,4,4,Eigen::RowMajor>> result(output);
  result=transform;
  return 0;
}
