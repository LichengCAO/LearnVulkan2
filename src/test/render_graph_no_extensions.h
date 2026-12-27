#pragma once

// Force-include this file when compiling render_graph.cpp for the isolated
// planner test. Keep the SDK's declarations so the test can submit real bits.
#include "common.h"
#undef VK_EXT_mesh_shader
#undef VK_KHR_ray_tracing_pipeline
#undef VK_KHR_acceleration_structure
