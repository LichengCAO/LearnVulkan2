#include "utility/render_graph/render_graph.h"

namespace
{
	void CheckRejected(const auto& resolve, const char* reason)
	{
		try
		{
			resolve();
		}
		catch (const std::runtime_error& error)
		{
			CHECK_TRUE(std::string(error.what()).find(reason) != std::string::npos, error.what());
			return;
		}
		CHECK_TRUE(false, "A barrier accepted an unavailable extension bit!");
	}

	void TestMissingExtensions()
	{
		RenderGraph graph;
		RenderGraph::BufferInfo buffer;
		buffer.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddBuffer("data", buffer);
		RenderGraph::GraphicsPassInfo pass;
		pass.AddDescriptorStorageBuffer("data", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("write", pass);
		const auto plan = graph.Build();
		const auto& edge = plan->GetSubmitBatch(0).graphicsGroups.at(0).prologueBarriers.at(0);
		const auto core = plan->GetBarrierMasks(edge, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		CHECK_TRUE(core.srcStageMask == VK_PIPELINE_STAGE_TRANSFER_BIT && core.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT &&
			core.dstStageMask == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT &&
			core.dstAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));

		for (const auto stage : { VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT, VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
			VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR })
		{
			CheckRejected([&] { plan->GetBarrierMasks(edge, stage); }, "Unsupported render graph pipeline stage");
			CheckRejected([&] { plan->GetBarrierMasks(edge, stage | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT); },
				"Unsupported render graph pipeline stage");
		}
		for (const auto access : { VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR })
		{
			CheckRejected([&] { plan->GetBarrierMasks(edge, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT | access); },
				"Unsupported render graph access");
		}
	}
}

auto main() -> int
{
	try
	{
		TestMissingExtensions();
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << std::endl;
		return EXIT_FAILURE;
	}
	return EXIT_SUCCESS;
}
