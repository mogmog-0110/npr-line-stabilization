# windy_cloth — リアルタイム布+風デモ（NPR 輪郭線安定化の実演 DLL）
add_library(windy_cloth SHARED windy_cloth_dll.cpp)
target_link_libraries(windy_cloth PRIVATE mitiru)

if(TARGET mitiru_host)
	set(_runtime_dir "$<TARGET_FILE_DIR:mitiru_host>/windy_cloth")
	set_target_properties(windy_cloth PROPERTIES
		RUNTIME_OUTPUT_DIRECTORY "${_runtime_dir}"
		LIBRARY_OUTPUT_DIRECTORY "${_runtime_dir}")

	# assets/（透明 HUD scene.html）を DLL 隣へ配備
	file(GLOB_RECURSE _wc_assets CONFIGURE_DEPENDS
		"${CMAKE_CURRENT_SOURCE_DIR}/assets/*")
	set(_wc_stamp "${CMAKE_CURRENT_BINARY_DIR}/windy_cloth_assets.stamp")
	add_custom_command(
		OUTPUT  "${_wc_stamp}"
		COMMAND ${CMAKE_COMMAND} -E copy_directory
			"${CMAKE_CURRENT_SOURCE_DIR}/assets"
			"${_runtime_dir}/assets"
		COMMAND ${CMAKE_COMMAND} -E touch "${_wc_stamp}"
		DEPENDS ${_wc_assets}
		VERBATIM)
	add_custom_target(windy_cloth_assets ALL DEPENDS "${_wc_stamp}")
	add_dependencies(windy_cloth windy_cloth_assets)
endif()
