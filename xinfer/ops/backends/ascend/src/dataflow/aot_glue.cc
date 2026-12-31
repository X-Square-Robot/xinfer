// TVM-FFI dispatch wrappers for Ascend 950DT dataflow kernels.
#include "common/aot_glue.h"

#include <cstdint>

namespace xinfer::aot::dataflow_glue {
using xinfer::aot::glue::TensorView;

extern "C" {
int32_t xinfer_aot_dataflow_adarms_single_call(
    void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_adarms_single_get_last_error();

int32_t xinfer_aot_dataflow_adarms_gated_call(
    void*, void*, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_adarms_gated_get_last_error();

int32_t xinfer_aot_dataflow_adarms_double_call(
    void*, void*, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_adarms_double_get_last_error();

int32_t xinfer_aot_dataflow_action_preamble_call(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_preamble_get_last_error();

int32_t xinfer_aot_dataflow_identity_mlp_chain_call(
    void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*, void*,
    void*, void*, void*, void*, void*, void*,
    void*, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_identity_mlp_chain_get_last_error();

int32_t xinfer_aot_dataflow_post_attn_mlp_norm_call(
    void*, void*, void*, void*, void*,
    void*, void*, void*, void*,
    void*, void*, void*,
    int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_post_attn_mlp_norm_get_last_error();

int32_t xinfer_aot_dataflow_gated_post_attn_mlp_call(
    void*, void*, void*, void*, void*, void*,
    void*, void*, void*,
    void*, void*, void*, void*,
    void*, void*,
    int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_gated_post_attn_mlp_get_last_error();

int32_t xinfer_aot_dataflow_action_qkv_norm_rope_kvcache_call(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_qkv_norm_rope_kvcache_get_last_error();

int32_t xinfer_aot_dataflow_action_attn_scan64_d256_call(
    void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_attn_scan64_d256_get_last_error();

int32_t xinfer_aot_dataflow_action_attn_reduce_d256_call(
    void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_attn_reduce_d256_get_last_error();

int32_t xinfer_aot_dataflow_action_euler_head_call(
    void*, void*, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_euler_head_get_last_error();

int32_t xinfer_aot_dataflow_action_qkv_rope_kvcache_call(
    void*, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_qkv_rope_kvcache_get_last_error();

int32_t xinfer_aot_dataflow_action_attn_scan64_d128_call(
    void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_attn_scan64_d128_get_last_error();

int32_t xinfer_aot_dataflow_action_attn_reduce_d128_call(
    void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_action_attn_reduce_d128_get_last_error();

int32_t xinfer_aot_dataflow_vision_gemm_epilogue_call(
    void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_vision_gemm_epilogue_get_last_error();

int32_t xinfer_aot_dataflow_vision_layernorm_cast_call(
    void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_vision_layernorm_cast_get_last_error();

int32_t xinfer_aot_dataflow_vision_res_layernorm_call(
    void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_vision_res_layernorm_get_last_error();

int32_t xinfer_aot_dataflow_prefill_gemm_swiglu_call(
    void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_prefill_gemm_swiglu_get_last_error();

int32_t xinfer_aot_dataflow_prefill_gdn_prestate_call(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_prefill_gdn_prestate_get_last_error();

int32_t xinfer_aot_dataflow_prefill_qkv_norm_split_call(
    void*, void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_prefill_qkv_norm_split_get_last_error();

int32_t xinfer_aot_dataflow_prefill_rope_d64_bhsd_call(
    void*, void*, void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_prefill_rope_d64_bhsd_get_last_error();

int32_t xinfer_aot_dataflow_prefill_attn_gate_call(
    void*, void*, void*,
    int64_t, int64_t, int64_t, int64_t, void* stream);
const char* xinfer_aot_dataflow_prefill_attn_gate_get_last_error();
}

void dataflow_adarms_single(
    TensorView out, TensorView gate_out, TensorView x_in,
    TensorView mod_in, TensorView pmod_in, TensorView prows_in,
    int64_t eps_bits, int64_t inv_d_bits, int64_t batch_b, int64_t seq_l,
    int64_t cols_d, int64_t has_pinned) {
  xinfer::aot::glue::Launch(
      "dataflow_adarms_single",
      xinfer_aot_dataflow_adarms_single_call,
      xinfer_aot_dataflow_adarms_single_get_last_error,
      out, gate_out, x_in, mod_in, pmod_in, prows_in,
      eps_bits, inv_d_bits, batch_b, seq_l, cols_d, has_pinned);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_adarms_single, xinfer::aot::dataflow_glue::dataflow_adarms_single);

void dataflow_adarms_gated(
    TensorView out, TensorView gate_out, TensorView res_out,
    TensorView res_in, TensorView br_in, TensorView bg_in,
    TensorView mod_in, TensorView pmod_in, TensorView prows_in,
    int64_t eps_bits, int64_t inv_d_bits, int64_t batch_b, int64_t seq_l,
    int64_t cols_d, int64_t bg_bcast, int64_t has_pinned) {
  xinfer::aot::glue::Launch(
      "dataflow_adarms_gated",
      xinfer_aot_dataflow_adarms_gated_call,
      xinfer_aot_dataflow_adarms_gated_get_last_error,
      out, gate_out, res_out, res_in, br_in, bg_in, mod_in, pmod_in, prows_in,
      eps_bits, inv_d_bits, batch_b, seq_l, cols_d, bg_bcast, has_pinned);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_adarms_gated, xinfer::aot::dataflow_glue::dataflow_adarms_gated);

void dataflow_adarms_double(
    TensorView res_io, TensorView br_io, TensorView gate_out, TensorView pg_in,
    TensorView mod_a_in, TensorView mod_b_in, TensorView pmod_a_in, TensorView pmod_b_in, TensorView prows_in,
    int64_t eps_bits, int64_t inv_d_bits, int64_t batch_b, int64_t seq_l,
    int64_t cols_d, int64_t pg_bcast, int64_t has_pinned) {
  xinfer::aot::glue::Launch(
      "dataflow_adarms_double",
      xinfer_aot_dataflow_adarms_double_call,
      xinfer_aot_dataflow_adarms_double_get_last_error,
      res_io, br_io, gate_out, pg_in, mod_a_in, mod_b_in, pmod_a_in, pmod_b_in, prows_in,
      eps_bits, inv_d_bits, batch_b, seq_l, cols_d, pg_bcast, has_pinned);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_adarms_double, xinfer::aot::dataflow_glue::dataflow_adarms_double);

void dataflow_action_preamble(
    TensorView cos_out, TensorView sin_out, TensorView pinned_rows_out, TensorView prefix_len_out,
    TensorView z_out, TensorView padding_out, TensorView positions, TensorView inv_freq,
    TensorView inference_delay, TensorView noise, TensorView prefix_in, TensorView padding_action,
    int64_t rows, int64_t half, int64_t h_sec, int64_t w_sec, int64_t prefix_p,
    int64_t action_dim, int64_t has_pinned, int64_t has_z, int64_t has_padding) {
  xinfer::aot::glue::Launch(
      "dataflow_action_preamble",
      xinfer_aot_dataflow_action_preamble_call,
      xinfer_aot_dataflow_action_preamble_get_last_error,
      cos_out, sin_out, pinned_rows_out, prefix_len_out, z_out, padding_out,
      positions, inv_freq, inference_delay, noise, prefix_in, padding_action,
      rows, half, h_sec, w_sec, prefix_p, action_dim, has_pinned, has_z, has_padding);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_action_preamble, xinfer::aot::dataflow_glue::dataflow_action_preamble);

void dataflow_identity_mlp_chain(
    TensorView h_io, TensorView br_io, TensorView gate_io, TensorView normed_ws, TensorView hidden_ws,
    TensorView gu0, TensorView dn0, TensorView gu1, TensorView dn1, TensorView gu2, TensorView dn2,
    TensorView mod_in0, TensorView mod_post0, TensorView mod_in1, TensorView mod_post1, TensorView mod_in2, TensorView mod_post2,
    TensorView pmod_in0, TensorView pmod_post0, TensorView pmod_in1, TensorView pmod_post1, TensorView pmod_in2, TensorView pmod_post2,
    TensorView pinned_rows, int64_t eps_bits, int64_t inv_d_bits, int64_t has_init, int64_t has_pinned) {
  xinfer::aot::glue::Launch(
      "dataflow_identity_mlp_chain",
      xinfer_aot_dataflow_identity_mlp_chain_call,
      xinfer_aot_dataflow_identity_mlp_chain_get_last_error,
      h_io, br_io, gate_io, normed_ws, hidden_ws,
      gu0, dn0, gu1, dn1, gu2, dn2,
      mod_in0, mod_post0, mod_in1, mod_post1, mod_in2, mod_post2,
      pmod_in0, pmod_post0, pmod_in1, pmod_post1, pmod_in2, pmod_post2,
      pinned_rows, eps_bits, inv_d_bits, has_init, has_pinned);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_identity_mlp_chain, xinfer::aot::dataflow_glue::dataflow_identity_mlp_chain);

void dataflow_post_attn_mlp_norm(
    TensorView h_out, TensorView normed_next, TensorView proj_ws, TensorView mid_ws, TensorView hid_ws,
    TensorView attn_in, TensorView res_in, TensorView o_nk, TensorView post_norm,
    TensorView gu_packed, TensorView dn_nk, TensorView next_norm,
    int64_t eps_bits, int64_t inv_d_bits) {
  xinfer::aot::glue::Launch(
      "dataflow_post_attn_mlp_norm",
      xinfer_aot_dataflow_post_attn_mlp_norm_call,
      xinfer_aot_dataflow_post_attn_mlp_norm_get_last_error,
      h_out, normed_next, proj_ws, mid_ws, hid_ws,
      attn_in, res_in, o_nk, post_norm, gu_packed, dn_nk, next_norm,
      eps_bits, inv_d_bits);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_post_attn_mlp_norm, xinfer::aot::dataflow_glue::dataflow_post_attn_mlp_norm);

void dataflow_gated_post_attn_mlp(
    TensorView h_out, TensorView br_out, TensorView gate_out, TensorView proj_ws, TensorView mid_ws, TensorView hid_ws,
    TensorView attn_in, TensorView res_in, TensorView br_gate_in,
    TensorView o_nk, TensorView post_mod, TensorView ppost_mod, TensorView prows_in,
    TensorView gu_packed, TensorView dn_nk,
    int64_t eps_bits, int64_t inv_d_bits, int64_t bg_bcast, int64_t has_pinned) {
  xinfer::aot::glue::Launch(
      "dataflow_gated_post_attn_mlp",
      xinfer_aot_dataflow_gated_post_attn_mlp_call,
      xinfer_aot_dataflow_gated_post_attn_mlp_get_last_error,
      h_out, br_out, gate_out, proj_ws, mid_ws, hid_ws,
      attn_in, res_in, br_gate_in, o_nk, post_mod, ppost_mod, prows_in,
      gu_packed, dn_nk, eps_bits, inv_d_bits, bg_bcast, has_pinned);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_gated_post_attn_mlp, xinfer::aot::dataflow_glue::dataflow_gated_post_attn_mlp);

void dataflow_action_qkv_norm_rope_kvcache(
    TensorView q_bnsd, TensorView gate_out, TensorView k_cache, TensorView v_cache,
    TensorView x_in, TensorView w_qkv, TensorView q_gamma, TensorView k_gamma,
    TensorView cos_in, TensorView sin_in, int64_t eps_bits, int64_t cap, int64_t start) {
  xinfer::aot::glue::Launch(
      "dataflow_action_qkv_norm_rope_kvcache",
      xinfer_aot_dataflow_action_qkv_norm_rope_kvcache_call,
      xinfer_aot_dataflow_action_qkv_norm_rope_kvcache_get_last_error,
      q_bnsd, gate_out, k_cache, v_cache, x_in, w_qkv, q_gamma, k_gamma, cos_in, sin_in,
      eps_bits, cap, start);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_action_qkv_norm_rope_kvcache, xinfer::aot::dataflow_glue::dataflow_action_qkv_norm_rope_kvcache);

void dataflow_action_attn_scan64_d256(
    TensorView o_part, TensorView ml_part, TensorView q_in, TensorView k_bnsd, TensorView v_bnsd,
    TensorView flash_mask, TensorView prefix_len,
    int64_t b, int64_t sq, int64_t l, int64_t n_chunks, int64_t new_pos,
    int64_t q_is_bnsd, int64_t has_mask, int64_t fm_b_stride, int64_t fm_h_stride, int64_t scale_bits) {
  xinfer::aot::glue::Launch(
      "dataflow_action_attn_scan64_d256",
      xinfer_aot_dataflow_action_attn_scan64_d256_call,
      xinfer_aot_dataflow_action_attn_scan64_d256_get_last_error,
      o_part, ml_part, q_in, k_bnsd, v_bnsd, flash_mask, prefix_len,
      b, sq, l, n_chunks, new_pos, q_is_bnsd, has_mask, fm_b_stride, fm_h_stride, scale_bits);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_action_attn_scan64_d256, xinfer::aot::dataflow_glue::dataflow_action_attn_scan64_d256);

void dataflow_action_attn_reduce_d256(
    TensorView out_thd, TensorView o_part, TensorView ml_part, TensorView gate_thd,
    int64_t b, int64_t sq, int64_t n_chunks, int64_t has_gate, int64_t g_b_stride, int64_t g_row_stride) {
  xinfer::aot::glue::Launch(
      "dataflow_action_attn_reduce_d256",
      xinfer_aot_dataflow_action_attn_reduce_d256_call,
      xinfer_aot_dataflow_action_attn_reduce_d256_get_last_error,
      out_thd, o_part, ml_part, gate_thd, b, sq, n_chunks, has_gate, g_b_stride, g_row_stride);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_action_attn_reduce_d256, xinfer::aot::dataflow_glue::dataflow_action_attn_reduce_d256);

void dataflow_action_euler_head(
    TensorView out_f32, TensorView x_in, TensorView h_in, TensorView w_in,
    TensorView dof_in, TensorView pad_in, TensorView pin_i32, TensorView pin_i64, TensorView pinv_in,
    int64_t b, int64_t m, int64_t a, int64_t k, int64_t dt_bits,
    int64_t has_dof, int64_t has_pin, int64_t pin_is_i64, int64_t has_pinv) {
  xinfer::aot::glue::Launch(
      "dataflow_action_euler_head",
      xinfer_aot_dataflow_action_euler_head_call,
      xinfer_aot_dataflow_action_euler_head_get_last_error,
      out_f32, x_in, h_in, w_in, dof_in, pad_in, pin_i32, pin_i64, pinv_in,
      b, m, a, k, dt_bits, has_dof, has_pin, pin_is_i64, has_pinv);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dataflow_action_euler_head, xinfer::aot::dataflow_glue::dataflow_action_euler_head);

void dataflow_action_qkv_rope_kvcache(
    TensorView q_thd, TensorView k_cache, TensorView v_cache,
    TensorView x_in, TensorView w_qkv, TensorView bias_in, TensorView cos_in, TensorView sin_in,
    int64_t cap, int64_t start, int64_t has_bias, int64_t bias_is_f32) {
  xinfer::aot::glue::Launch(
      "dataflow_action_qkv_rope_kvcache",
      xinfer_aot_dataflow_action_qkv_rope_kvcache_call,
      xinfer_aot_dataflow_action_qkv_rope_kvcache_get_last_error,
      q_thd, k_cache, v_cache, x_in, w_qkv, bias_in, cos_in, sin_in,
      cap, start, has_bias, bias_is_f32);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_action_qkv_rope_kvcache, xinfer::aot::dataflow_glue::dataflow_action_qkv_rope_kvcache);

void dataflow_action_attn_scan64_d128(
    TensorView o_part, TensorView ml_part, TensorView q_in, TensorView k_bnsd, TensorView v_bnsd,
    TensorView flash_mask, TensorView prefix_len,
    int64_t b, int64_t sq, int64_t l, int64_t n_chunks, int64_t new_pos,
    int64_t q_is_bnsd, int64_t has_mask, int64_t fm_b_stride, int64_t fm_h_stride, int64_t scale_bits) {
  xinfer::aot::glue::Launch(
      "dataflow_action_attn_scan64_d128",
      xinfer_aot_dataflow_action_attn_scan64_d128_call,
      xinfer_aot_dataflow_action_attn_scan64_d128_get_last_error,
      o_part, ml_part, q_in, k_bnsd, v_bnsd, flash_mask, prefix_len,
      b, sq, l, n_chunks, new_pos, q_is_bnsd, has_mask, fm_b_stride, fm_h_stride, scale_bits);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_action_attn_scan64_d128, xinfer::aot::dataflow_glue::dataflow_action_attn_scan64_d128);

void dataflow_action_attn_reduce_d128(
    TensorView out_thd, TensorView o_part, TensorView ml_part, TensorView gate_thd,
    int64_t b, int64_t sq, int64_t n_chunks, int64_t has_gate, int64_t g_b_stride, int64_t g_row_stride) {
  xinfer::aot::glue::Launch(
      "dataflow_action_attn_reduce_d128",
      xinfer_aot_dataflow_action_attn_reduce_d128_call,
      xinfer_aot_dataflow_action_attn_reduce_d128_get_last_error,
      out_thd, o_part, ml_part, gate_thd, b, sq, n_chunks, has_gate, g_b_stride, g_row_stride);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_action_attn_reduce_d128, xinfer::aot::dataflow_glue::dataflow_action_attn_reduce_d128);

void dataflow_vision_gemm_epilogue(
    TensorView out, TensorView x, TensorView weight, TensorView bias, TensorView residual,
    int64_t m, int64_t n, int64_t k, int64_t act_mode, int64_t has_bias,
    int64_t has_residual, int64_t bias_is_f32) {
  xinfer::aot::glue::Launch(
      "dataflow_vision_gemm_epilogue",
      xinfer_aot_dataflow_vision_gemm_epilogue_call,
      xinfer_aot_dataflow_vision_gemm_epilogue_get_last_error,
      out, x, weight, bias, residual, m, n, k, act_mode, has_bias, has_residual, bias_is_f32);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_vision_gemm_epilogue, xinfer::aot::dataflow_glue::dataflow_vision_gemm_epilogue);

void dataflow_vision_layernorm_cast(
    TensorView out, TensorView x, TensorView weight, TensorView bias,
    int64_t eps_bits, int64_t inv_d_bits, int64_t rows, int64_t cols,
    int64_t w_is_f32, int64_t b_is_f32) {
  xinfer::aot::glue::Launch(
      "dataflow_vision_layernorm_cast",
      xinfer_aot_dataflow_vision_layernorm_cast_call,
      xinfer_aot_dataflow_vision_layernorm_cast_get_last_error,
      out, x, weight, bias, eps_bits, inv_d_bits, rows, cols, w_is_f32, b_is_f32);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_vision_layernorm_cast, xinfer::aot::dataflow_glue::dataflow_vision_layernorm_cast);

void dataflow_vision_res_layernorm(
    TensorView norm_out, TensorView res_out, TensorView x, TensorView residual,
    TensorView proj_bias, TensorView gamma, TensorView beta,
    int64_t eps_bits, int64_t inv_d_bits, int64_t rows, int64_t cols,
    int64_t has_proj_bias, int64_t pb_is_f32, int64_t w_is_f32, int64_t b_is_f32) {
  xinfer::aot::glue::Launch(
      "dataflow_vision_res_layernorm",
      xinfer_aot_dataflow_vision_res_layernorm_call,
      xinfer_aot_dataflow_vision_res_layernorm_get_last_error,
      norm_out, res_out, x, residual, proj_bias, gamma, beta,
      eps_bits, inv_d_bits, rows, cols, has_proj_bias, pb_is_f32, w_is_f32, b_is_f32);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_vision_res_layernorm, xinfer::aot::dataflow_glue::dataflow_vision_res_layernorm);

void dataflow_prefill_gemm_swiglu(
    TensorView out, TensorView x, TensorView weight, TensorView bias,
    int64_t m, int64_t n_half, int64_t k, int64_t has_bias, int64_t bias_is_f32) {
  xinfer::aot::glue::Launch(
      "dataflow_prefill_gemm_swiglu",
      xinfer_aot_dataflow_prefill_gemm_swiglu_call,
      xinfer_aot_dataflow_prefill_gemm_swiglu_get_last_error,
      out, x, weight, bias, m, n_half, k, has_bias, bias_is_f32);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_prefill_gemm_swiglu, xinfer::aot::dataflow_glue::dataflow_prefill_gemm_swiglu);

void dataflow_prefill_gdn_prestate(
    TensorView q_out, TensorView k_out, TensorView v_out, TensorView beta_out, TensorView g_out,
    TensorView qkv_in, TensorView zba_in, TensorView conv_taps, TensorView dt_f32, TensorView premul_f32,
    int64_t rows, int64_t hk, int64_t hv, int64_t dk, int64_t dv, int64_t ldqkv, int64_t ldzba) {
  xinfer::aot::glue::Launch(
      "dataflow_prefill_gdn_prestate",
      xinfer_aot_dataflow_prefill_gdn_prestate_call,
      xinfer_aot_dataflow_prefill_gdn_prestate_get_last_error,
      q_out, k_out, v_out, beta_out, g_out, qkv_in, zba_in, conv_taps, dt_f32, premul_f32,
      rows, hk, hv, dk, dv, ldqkv, ldzba);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_prefill_gdn_prestate, xinfer::aot::dataflow_glue::dataflow_prefill_gdn_prestate);

void dataflow_prefill_qkv_norm_split(
    TensorView q_bhsd, TensorView k_bhsd, TensorView v_bhsd, TensorView gate_out,
    TensorView packed, TensorView q_norm, TensorView k_norm,
    int64_t eps_bits, int64_t inv_hd_bits, int64_t rows, int64_t qn_is_f32, int64_t kn_is_f32) {
  xinfer::aot::glue::Launch(
      "dataflow_prefill_qkv_norm_split",
      xinfer_aot_dataflow_prefill_qkv_norm_split_call,
      xinfer_aot_dataflow_prefill_qkv_norm_split_get_last_error,
      q_bhsd, k_bhsd, v_bhsd, gate_out, packed, q_norm, k_norm,
      eps_bits, inv_hd_bits, rows, qn_is_f32, kn_is_f32);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_prefill_qkv_norm_split, xinfer::aot::dataflow_glue::dataflow_prefill_qkv_norm_split);

void dataflow_prefill_rope_d64_bhsd(
    TensorView q_out, TensorView k_out, TensorView q_in, TensorView k_in,
    TensorView cos_in, TensorView sin_in,
    int64_t batch, int64_t rows, int64_t num_heads, int64_t kv_heads, int64_t cos_stride_b) {
  xinfer::aot::glue::Launch(
      "dataflow_prefill_rope_d64_bhsd",
      xinfer_aot_dataflow_prefill_rope_d64_bhsd_call,
      xinfer_aot_dataflow_prefill_rope_d64_bhsd_get_last_error,
      q_out, k_out, q_in, k_in, cos_in, sin_in, batch, rows, num_heads, kv_heads, cos_stride_b);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_prefill_rope_d64_bhsd, xinfer::aot::dataflow_glue::dataflow_prefill_rope_d64_bhsd);

void dataflow_prefill_attn_gate(
    TensorView out, TensorView attn_out, TensorView gate_in,
    int64_t rows, int64_t num_heads, int64_t head_dim, int64_t is_bnsd) {
  xinfer::aot::glue::Launch(
      "dataflow_prefill_attn_gate",
      xinfer_aot_dataflow_prefill_attn_gate_call,
      xinfer_aot_dataflow_prefill_attn_gate_get_last_error,
      out, attn_out, gate_in, rows, num_heads, head_dim, is_bnsd);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    dataflow_prefill_attn_gate, xinfer::aot::dataflow_glue::dataflow_prefill_attn_gate);

}  // namespace xinfer::aot::dataflow_glue
