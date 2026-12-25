#pragma once
// C ABI: caller owns buffers; no retained pointers, allocation, or shared state.
// Status: 0 success, 1 invalid input, 2 infeasible equilibrium, 3 numeric overflow.
// Outputs are untouched on error. All arrays contain doubles, matrices row-major.
extern "C" {
int wbc_abi_version();
int wbc_cop(const double* state, double reference, const double* gain,
            const double* bounds, double* command, int* saturated);
int wbc_lipm_step(double height, double gravity, double dt, const double* state,
                  double cop, double* next);
int wbc_planar_fk(const double* angles, const double* lengths, int count,
                  double* transform_row_major);
}
