#pragma once
// Nominal: p3,v3,R9(row-major),bg3,ba3,anchors6. Covariance: 21x21 row-major.
// Config: gyro/accel density, gyro/accel bias RW, anchor/rejected RW, contact std,
// NIS gate, slip gate. Caller-owned arrays; no retained state or shared globals.
extern "C" {
int wbc_eskf_predict(double* state, double* covariance, const double* gyro,
                     const double* accel, double dt, const double* config,
                     const int* trusted);
// Returns 0 accepted, 2 gated, 1 invalid/numerical failure. nis=-1 if pre-gated.
int wbc_eskf_contact(double* state, double* covariance, const double* relative,
                     int side, int trusted, double speed, const double* extra_covariance,
                     const double* config, double* nis);
}
