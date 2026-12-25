#include "wbc_eskf.h"
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <cmath>
namespace {
using M=Eigen::Matrix<double,21,21>;
using V=Eigen::Matrix<double,21,1>;
using RMap=Eigen::Map<Eigen::Matrix<double,3,3,Eigen::RowMajor>>;
using PMap=Eigen::Map<Eigen::Matrix<double,21,21,Eigen::RowMajor>>;
Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
 Eigen::Matrix3d k;k<<0,-v.z(),v.y(),v.z(),0,-v.x(),-v.y(),v.x(),0;return k;
}
Eigen::Matrix3d exponential(const Eigen::Vector3d& v) {
 const double angle=v.norm();
 if(angle<1e-12) return Eigen::Matrix3d::Identity()+skew(v)+.5*skew(v)*skew(v);
 return Eigen::AngleAxisd(angle,v/angle).toRotationMatrix();
}
Eigen::Matrix3d right_jacobian(const Eigen::Vector3d& v) {
 const double a=v.norm();const Eigen::Matrix3d k=skew(v);
 if(a<1e-6)return Eigen::Matrix3d::Identity()-.5*k+k*k/6.;
 return Eigen::Matrix3d::Identity()-(1-std::cos(a))/(a*a)*k+(a-std::sin(a))/(a*a*a)*k*k;
}
bool valid(const double* s,const double* p,const double* cfg) {
 if(!s||!p||!cfg)return false;
 for(int i=0;i<27;++i)if(!std::isfinite(s[i]))return false;
 for(int i=0;i<441;++i)if(!std::isfinite(p[i]))return false;
 for(int i=0;i<9;++i)if(!std::isfinite(cfg[i])||cfg[i]<=0)return false;
 return true;
}
}
extern "C" int wbc_eskf_predict(double* state,double* covariance,const double* gyro,
 const double* accel,double dt,const double* cfg,const int* trusted) {
 if(!valid(state,covariance,cfg)||!gyro||!accel||!trusted||!std::isfinite(dt)||dt<=0||dt>.02)return 1;
 const Eigen::Map<const Eigen::Vector3d> measured_w(gyro),measured_a(accel);
 if(!measured_w.allFinite()||!measured_a.allFinite())return 1;
 const Eigen::Vector3d p=Eigen::Map<Eigen::Vector3d>(state),v=Eigen::Map<Eigen::Vector3d>(state+3);
 const Eigen::Matrix3d r=RMap(state+6);
 const Eigen::Vector3d w=measured_w-Eigen::Map<Eigen::Vector3d>(state+15);
 const Eigen::Vector3d a=measured_a-Eigen::Map<Eigen::Vector3d>(state+18);
 M f=M::Zero();f.block<3,3>(0,3).setIdentity();f.block<3,3>(3,6)=-r*skew(a);
 f.block<3,3>(3,12)=-r;f.block<3,3>(6,6)=-skew(w);f.block<3,3>(6,9)=-Eigen::Matrix3d::Identity();
 M qc=M::Zero();
 qc.block<3,3>(3,3)=Eigen::Matrix3d::Identity()*cfg[1]*cfg[1];
 qc.block<3,3>(6,6)=Eigen::Matrix3d::Identity()*cfg[0]*cfg[0];
 qc.block<3,3>(9,9)=Eigen::Matrix3d::Identity()*cfg[2]*cfg[2];
 qc.block<3,3>(12,12)=Eigen::Matrix3d::Identity()*cfg[3]*cfg[3];
 for(int i=0;i<2;++i){double density=trusted[i]?cfg[4]:cfg[5];qc.block<3,3>(15+3*i,15+3*i)=Eigen::Matrix3d::Identity()*density*density;}
 const M f2=f*f;const M phi=M::Identity()+f*dt+.5*f2*dt*dt;
 M qd=M::Zero();
 for(double sign:{-1.,1.}){double t=dt*(.5+sign*.5/std::sqrt(3.));M tr=M::Identity()+f*t+.5*f2*t*t;qd+=.5*dt*tr*qc*tr.transpose();}
 M updated=phi*PMap(covariance)*phi.transpose()+qd;updated=(.5*(updated+updated.transpose())).eval();
 Eigen::Vector3d acceleration=r*exponential(.5*w*dt)*a+Eigen::Vector3d(0,0,-9.81);
 Eigen::Vector3d pn=p+v*dt+.5*acceleration*dt*dt,vn=v+acceleration*dt;
 Eigen::Matrix3d rn=Eigen::Quaterniond(r*exponential(w*dt)).normalized().toRotationMatrix();
 if(!updated.allFinite()||!pn.allFinite()||!vn.allFinite()||!rn.allFinite())return 1;
 Eigen::Map<Eigen::Vector3d> pout(state),vout(state+3);RMap rout(state+6);PMap pcov(covariance);
 pout=pn;vout=vn;rout=rn;pcov=updated;return 0;
}
extern "C" int wbc_eskf_contact(double* state,double* covariance,const double* relative,
 int side,int trusted,double speed,const double* extra,const double* cfg,double* nis) {
 if(!valid(state,covariance,cfg)||!relative||!extra||!nis||side<0||side>1||!std::isfinite(speed))return 1;
 const Eigen::Map<const Eigen::Vector3d> foot(relative);
 const Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>> extra_noise(extra);
 if(!foot.allFinite()||!extra_noise.allFinite())return 1;
 if(!trusted||std::abs(speed)>cfg[8]){*nis=-1;return 2;}
 const Eigen::Matrix3d r=RMap(state+6);
 Eigen::Matrix<double,3,21> h=Eigen::Matrix<double,3,21>::Zero();
 h.block<3,3>(0,0).setIdentity();h.block<3,3>(0,6)=-r*skew(foot);
 h.block<3,3>(0,15+3*side)=-Eigen::Matrix3d::Identity();
 const Eigen::Vector3d residual=Eigen::Map<Eigen::Vector3d>(state+21+3*side)-(Eigen::Map<Eigen::Vector3d>(state)+r*foot);
 const M prior=PMap(covariance);const Eigen::Matrix3d noise=extra_noise+Eigen::Matrix3d::Identity()*cfg[6]*cfg[6];
 Eigen::Matrix3d innovation=h*prior*h.transpose()+noise;
 Eigen::LDLT<Eigen::Matrix3d> solve(innovation);
 if(solve.info()!=Eigen::Success||!solve.isPositive())return 1;
 *nis=residual.dot(solve.solve(residual));
 if(!std::isfinite(*nis))return 1;
 if(*nis>cfg[7])return 2;
 const Eigen::Matrix<double,21,3> gain=solve.solve((prior*h.transpose()).transpose()).transpose();
 const V delta=gain*residual;
 const M left=M::Identity()-gain*h;
 M reset=M::Identity();reset.block<3,3>(6,6)=right_jacobian(delta.segment<3>(6));
 M updated=reset*(left*prior*left.transpose()+gain*noise*gain.transpose())*reset.transpose();
 updated=(.5*(updated+updated.transpose())).eval();
 if(!updated.allFinite()||!delta.allFinite())return 1;
 Eigen::Map<Eigen::Vector3d> p(state),v(state+3),bg(state+15),ba(state+18);
 p+=delta.segment<3>(0);v+=delta.segment<3>(3);bg+=delta.segment<3>(9);ba+=delta.segment<3>(12);
 RMap rout(state+6);rout=r*exponential(delta.segment<3>(6));
 for(int i=0;i<2;++i){Eigen::Map<Eigen::Vector3d> anchor(state+21+i*3);anchor+=delta.segment<3>(15+3*i);}
 PMap pout(covariance);pout=updated;return 0;
}
