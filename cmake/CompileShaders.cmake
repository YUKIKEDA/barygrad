# CompileShaders.cmake — Offline HLSL -> embedded C++ DXIL headers via DXC -Fh
function(barygrad_compile_shaders TARGET_NAME OUT_HEADER_DIR)
  if(DEFINED DIRECTX_DXC_TOOL)
    set(_dxc_exe "${DIRECTX_DXC_TOOL}")
  else()
    find_program(_dxc_exe NAMES dxc dxc.exe)
  endif()

  if(NOT _dxc_exe)
    message(FATAL_ERROR "Barygrad: DXC compiler not found. Set DIRECTX_DXC_TOOL or install directx-dxc.")
  endif()

  file(MAKE_DIRECTORY "${OUT_HEADER_DIR}")
  set(_shader_list
    project_vertices
    project_vertices_general
    project_clip_vertices
    rasterize_depth_id
    rasterize_depth_id_clip
    rasterize_depth_id_ray
    rasterize_depth_id_proj
    rasterize_large_tri
    rasterize_geom
    rasterize_geom_clip
    rasterize_geom_ray
    rasterize_geom_interp
    rasterize_bwd
    interp_raster_bwd
    antialias_interp_raster_bwd
    interpolate_rasterize_bwd
    interpolate_fwd
    interpolate_bwd
    antialias_fwd
    antialias_loss_fwd
    antialias_bwd
    edgegrad_bwd
    extract_geom_channel
    extract_silhouette
    texture_fwd
    texture_bwd
    loss_mse
    vertex_update
    vertex_update_fused_i64
    buffer_fill_u32
    clip_w_bwd
    count_foreground
    loss_general
    laplacian_mul
    tri_normals_fwd
    tri_normals_bwd
    tri_normals_bwd_global
    normal_reg_fwd_bwd
    normal_reg_gather_bwd
    resolve_grad_i64
    uniform_adam_reduce
    uniform_adam_step_state
    uniform_adam_apply
    vertex_areas
    vertex_radii_from_areas
    elastic_filter_brute
    elastic_bbox_reduce
    elastic_morton_keys
    elastic_morton_keys_32
    radix_histogram
    radix_histogram_32
    radix_scan
    radix_scatter
    radix_scatter_32
    elastic_gather_sources
    elastic_lbvh_build
    elastic_lbvh_moments
    elastic_eval_bh
    elastic_eval_fmm
    over_composite
    scale_copy_f32
  )

  set(_generated_headers "")
  foreach(_name IN LISTS _shader_list)
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/${_name}.hlsl")
    set(_hdr "${OUT_HEADER_DIR}/${_name}_dxil.h")
    add_custom_command(
      OUTPUT "${_hdr}"
      COMMAND "${_dxc_exe}"
        -T cs_6_6
        -E main
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders"
        -Vn "g_${_name}_dxil"
        -Fh "${_hdr}"
        "${_src}"
      DEPENDS "${_src}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/common.hlsli"
      COMMENT "Compiling HLSL -> embedded DXIL header: ${_name}.hlsl"
      VERBATIM
    )
    list(APPEND _generated_headers "${_hdr}")
  endforeach()

  add_custom_target(barygrad_shaders DEPENDS ${_generated_headers})
  add_dependencies(${TARGET_NAME} barygrad_shaders)
endfunction()
