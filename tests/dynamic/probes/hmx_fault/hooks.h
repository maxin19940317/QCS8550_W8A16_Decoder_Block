// Force-included into linear_hmx.c only: routes its fallible calls through the hooks in fault.c.
#ifndef HMX_FAULT_HOOKS_H
#define HMX_FAULT_HOOKS_H
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hexkl_micro.h>

extern __typeof__(HAP_power_set) hook_power_set;
extern __typeof__(HAP_compute_res_acquire) hook_acquire;
extern __typeof__(HAP_compute_res_release) hook_release;
extern __typeof__(HAP_compute_res_attr_get_vtcm_ptr) hook_vtcm_ptr;
extern __typeof__(HAP_compute_res_hmx_lock) hook_lock;
extern __typeof__(HAP_compute_res_hmx_unlock) hook_unlock;
extern __typeof__(hexkl_micro_hmx_rm_to_wh_i8) hook_layout;
extern __typeof__(hexkl_micro_hmx_setup_acc_read_int32) hook_setup;
extern __typeof__(hexkl_micro_hmx_mm_u8i8) hook_mm;
extern __typeof__(hexkl_micro_hmx_acc_read_int32) hook_read;

#define HAP_power_set hook_power_set
#define HAP_compute_res_acquire hook_acquire
#define HAP_compute_res_release hook_release
#define HAP_compute_res_attr_get_vtcm_ptr hook_vtcm_ptr
#define HAP_compute_res_hmx_lock hook_lock
#define HAP_compute_res_hmx_unlock hook_unlock
#define hexkl_micro_hmx_rm_to_wh_i8 hook_layout
#define hexkl_micro_hmx_setup_acc_read_int32 hook_setup
#define hexkl_micro_hmx_mm_u8i8 hook_mm
#define hexkl_micro_hmx_acc_read_int32 hook_read
#endif
