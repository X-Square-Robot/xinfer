file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/aot/dataflow")

set(_DATAFLOW_NOFMA_SOURCES
  identity_mlp_chain
  post_attn_mlp_norm
  action_attn_mix
  vision_gemm_gelu
  prefill_gemm_swiglu
)

set(_DATAFLOW_VEC_SOURCES
  adarms_norm
  action_step_preamble
  vision_res_layernorm
  prefill_gdn_prestate
  prefill_qkv_rope_gate
)

foreach(_name IN LISTS _DATAFLOW_NOFMA_SOURCES)
  set(_src "${PROJECT_SOURCE_DIR}/dataflow/${_name}.asc")
  set(_obj "${CMAKE_BINARY_DIR}/aot/dataflow/${_name}.o")
  add_custom_command(
    OUTPUT "${_obj}"
    COMMAND ${CMAKE_COMMAND} -E env
      "BISHENG_HOME=${XINFER_BISHENG_HOME}"
      "ASCEND_HOME_PATH=${XINFER_BISHENG_HOME}"
      "ASCEND_TOOLKIT_HOME=${XINFER_BISHENG_HOME}"
      "PATH=${XINFER_BISHENG_HOME}/bin:$ENV{PATH}"
      "${XINFER_BISHENG_HOME}/bin/bisheng"
        -O2 -fPIC -std=c++20 -ffp-contract=off
        -mllvm -cce-aicore-dcpreload-args=false
        --npu-arch=${XINFER_SOC_COMPILE_TARGET_${XINFER_ASCEND_SOC}}
        -I "${_TL_INCLUDE}"
        -c "${_src}"
        -o "${_obj}"
    DEPENDS "${_src}" ${_TL_HEADERS}
    VERBATIM
  )
  list(APPEND _AOT_OBJECTS "${_obj}")
endforeach()

foreach(_name IN LISTS _DATAFLOW_VEC_SOURCES)
  set(_src "${PROJECT_SOURCE_DIR}/dataflow/${_name}.asc")
  set(_obj "${CMAKE_BINARY_DIR}/aot/dataflow/${_name}.o")
  add_custom_command(
    OUTPUT "${_obj}"
    COMMAND ${CMAKE_COMMAND} -E env
      "BISHENG_HOME=${XINFER_BISHENG_HOME}"
      "ASCEND_HOME_PATH=${XINFER_BISHENG_HOME}"
      "ASCEND_TOOLKIT_HOME=${XINFER_BISHENG_HOME}"
      "PATH=${XINFER_BISHENG_HOME}/bin:$ENV{PATH}"
      "${XINFER_BISHENG_HOME}/bin/bisheng"
        -O2 -fPIC -std=c++20
        -mllvm -cce-aicore-dcpreload-args=false
        --npu-arch=${XINFER_SOC_COMPILE_TARGET_${XINFER_ASCEND_SOC}}
        -I "${_TL_INCLUDE}"
        -c "${_src}"
        -o "${_obj}"
    DEPENDS "${_src}" ${_TL_HEADERS}
    VERBATIM
  )
  list(APPEND _AOT_OBJECTS "${_obj}")
endforeach()

list(APPEND KERNEL_${_SOC_UC}_SOURCES dataflow/aot_glue.cc)
