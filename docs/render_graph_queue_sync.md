# RenderGraph 外部资源 Queue 同步

## 构建与同步范围

RenderGraph 默认关闭。在 Device 构建中设置 `-DLVK2_ENABLE_RENDER_GRAPH=ON` 即可启用。
链接 `LVK2::lvk2` 的目标会继承 `MY_VULKAN_ENABLE_RENDER_GRAPH` 的值。
仅构建 `rhi_host` 时不包含 RenderGraph。

`Build()` 在 Host 上生成计划并返回 `RenderGraph::BuildSnapshot`，即共享的只读
`BuildResult`。可以通过 `snapshot->GetSubmitBatch()` 查看各组的 barrier，再用
`snapshot->GetBarrierMasks()` 查看队列所有权拆分前的阶段、访问掩码和布局。
对于外部资源，传入相应边界的 stage、access 和 image layout。空的进入或离开范围
分别使用 TOP_OF_PIPE 或 BOTTOM_OF_PIPE，且不得包含访问位。

队列等待保留 64 位 synchronization2 阶段。传统 barrier 和 subpass 依赖保留 task、
mesh、光线追踪和加速结构构建各自的阶段位，以及加速结构读写访问位。
细分的 copy、resolve、blit、clear 阶段映射到 TRANSFER，采样和存储访问映射到
对应的 SHADER_READ 或 SHADER_WRITE。无法转换的位会使转换失败，包括混合掩码
中无法转换的位。头文件中的扩展宏只表示声明可用，调用者仍需确保设备已启用
所需特性，且队列支持所声明的阶段。

## 目标

RenderGraph 的跨 queue 同步分为两类：

- Graph 内部的 graphics/compute 依赖由 Build 生成 `QueueSyncPlan`，Execute 使用临时 `QueueDependency` 连接对应 submit。
- Graph 边界同步绑定到具体 external resource，不提供 graph 级 semaphore 组。

同步使用 binary semaphore，不依赖 timeline semaphore。底层 semaphore 由 `SubmissionManager` 分配，并根据 submission frontier 延迟回收。

## Storage 访问模式

按 shader 对资源的实际访问声明 `RenderGraph::AccessMode`。`Read` 读取已有内容，
`Write` 写入且无需已有内容，`ReadWrite` 同时声明读取和写入。省略模式时使用
`ReadWrite`。Storage Image 在三种模式下都使用 `VK_IMAGE_LAYOUT_GENERAL`。

```cpp
using AccessMode = RenderGraph::AccessMode;
pass.AddStorageImage("source", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, {}, AccessMode::Read);
pass.AddDescriptorStorageBuffer("result", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, AccessMode::Write);
```

Image 的第三个参数仍为子资源范围。传入 `{}` 使用默认范围。Buffer 的模式作用于整个资源。
对于只读访问，内部资源必须有在调度中先执行的写入。对 Image，这个要求适用于声明范围内的每个
mip level 和 array layer。同一 pass 对同一范围的 `Read` 和 `Write` 声明合并为 `ReadWrite`。
内部资源的首次 `ReadWrite` 可以负责初始化，shader 必须先初始化它随后读取的内容。
外部资源的初始内容由调用者提供。

用 `Write` 声明覆盖写入时，本次写入必须提供声明范围内后续 pass 所需的全部内容。之前仅为
同一范围提供旧值的内部 pass 可以被裁剪。如果后续 pass 还需要范围内保留的旧值，使用
`ReadWrite`。仍然活跃的访问会按数据依赖和队列所有权要求同步。

## 内部资源的队列所有权

`Build()` 按逻辑队列排列独占资源的交接，不读取 Device 的队列族。交接发生在源队列的最后一次访问之后、目标队列的第一次访问之前。Buffer 以整个资源为单位，Image 以 mip level 和 array layer 为单位。一次交接可覆盖目标队列随后对该资源的多次读取。

实例根据实际队列族生成 Vulkan 命令。不同队列族之间使用匹配的 release 和 acquire barrier，并在 `ALL_COMMANDS` 阶段等待 semaphore。同队列族之间的资源交接等待目标访问所需的阶段，图像布局转换在目标队列执行。内部 Buffer 的创建仅支持 `VK_SHARING_MODE_EXCLUSIVE`。

跨队列族交接的内部资源由每次 `Execute()` 的首次写入初始化。调用者仍须在再次执行前完成上一次执行的 GPU 工作。

## 外部资源声明

外部资源创建时必须固定它在 RenderGraph 内的访问 queue：

```cpp
RenderGraph::BufferInfo buffer;
buffer.SetAsExternal(RenderGraph::QueueType::COMPUTE);

RenderGraph::ImageInfo image;
image.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
```

Build 会验证每个使用该资源的 pass。外部资源不能被声明 queue 之外的 pass 直接访问。因此每个外部资源只有一个有序的 submit 序列，不需要把一个 binary semaphore 扇出到多个 queue。

需要跨 queue 处理时，应先在声明 queue 上复制到 internal resource，再让 internal resource 使用现有的 graph 内 queue handoff。

## ExecuteInfo

具体资源和边界同步属于单次 Execute：

```cpp
struct ExternalBufferInfo
{
    Buffer *pBuffer;
    QueueDependency *pAcquireDependency;
    QueueDependency *pReleaseDependency;
    VkPipelineStageFlags2 enteringStage;
    VkAccessFlags2 enteringAccess;
    VkPipelineStageFlags2 leavingStage;
    VkAccessFlags2 leavingAccess;
};
```

Image 另外提供 entering/leaving layout。必须为图像指定有效的 `leavingLayout`，
不能把 `UNDEFINED`、`PREINITIALIZED` 或 `ZERO_INITIALIZED_EXT` 作为转换目标。

```cpp
ExecuteInfo executeInfo;
executeInfo.SetDeviceContext(context);
executeInfo.SetUpPass("draw", passInfo);
executeInfo.SetUpExternalBuffer("output", bufferInfo);
executeInfo.SetUpExternalImage("color", imageInfo);
executeInfo.SetGraphicsCompletionFence(graphicsFence);
executeInfo.SetComputeCompletionFence(computeFence);
instance.Execute(executeInfo);
```

`context` 是调用者持有的 `DeviceContext`。在其所属线程的 `StartFrame()` 与
`EndFrame()` 之间执行 Graph。`Execute()` 要求 Graph 使用的逻辑队列没有待提交的录制请求，并保留其他队列上的请求。
pass 回调通过 Graph 提供的命令缓冲录制。

`RenderGraphInstance` 构造时只为活跃 Pass 使用的内部资源创建物理存储。`Execute()` 只要求绑定活跃 Pass 使用的外部资源。已声明但未使用的外部资源可以省略绑定，只提供资源指针时会被忽略。如果为它提供 acquire 或 release 依赖，`Execute()` 会在提交前报错。

活跃的外部 `Buffer` 必须已创建。其 usage 必须包含资源声明和活跃 Pass 要求的标志。
如果资源声明指定了大小，实际容量必须达到声明值。

`BuildResult::GetBufferIndex()` 和 `GetImageIndex()` 返回活跃资源的物理索引。同一物理资源的别名共享索引。未声明的名称和没有活跃访问的资源分别报错。被裁 Pass 仍可按名称查询，其访问记录保留资源名称，物理索引为 `INVALID_INDEX`。

`RenderGraphInstance` 构造时准备提交批次、Pass 分组、队列同步边、内部资源 barrier，以及仅使用内部附件的 RenderPass 和 framebuffer 描述。同一实例后续的 `Execute()` 复用这些数据。

每次 `Execute()` 都要求通过 `ExecuteInfo::SetUpPass()` 提供所有活跃 Pass 的回调。清屏覆盖值、外部资源绑定和同步对象也取自当次的 `ExecuteInfo`。外部资源的 handle、stage、access 和 layout 决定当次的 barrier。含外部附件的 RenderPass 和 framebuffer 描述根据实际绑定的图像格式、样本数、尺寸和 view 准备。

默认将同一 submit 内同一逻辑队列的所有 PassGroup 放入一个录制输入。只有各组都能从独立的原生命令缓冲状态开始，且延后执行的原生录制回调可以并发运行时，才调用 `ExecuteInfo::CustomizeIndependentPassGroupRecording(true)`。如果某组沿用前一组的 pipeline、descriptor 或其他原生命令缓冲状态，使用默认设置。

启用后，每个完整 PassGroup 成为独立的录制输入。多 subpass 的 managed RenderPass 仍作为一个整体录制。`DeviceContext` 通过现有任务调度器录制，仍可合并只含无状态命令的输入。`PassProcess` 按原有顺序在 `DeviceContext` 所属线程运行。原生提交保持原有的批次、队列、组顺序和同步对象。

## 共享快照与在途帧

持有快照或由快照构造的 `RenderGraphInstance` 即可保留该版本的计划。编辑、重新构建或销毁
源图后，旧快照仍然可读，也可用来构造新 Instance。编辑和构建源图需要调用者排除并发访问。
已发布的快照可由不同线程同时读取。成功构建后，只要源图未修改，`Build()` 和 `GetBuildResult()` 返回同一个快照。

为每个在途帧持有一个 Instance。实例之间共享一份 `BuildResult` 的 pass、资源和调度元数据。
每个 Instance 仍各自创建活跃的内部物理 Buffer 和 Image，并持有绑定到这些资源的已编译 barrier、
渲染描述及执行数据。两帧在途时，内部物理资源和这些实例级数据有两份。Graph 计划使用的外部资源
由调用者分配，分别通过当次 `ExecuteInfo` 绑定。每个 Context 也单独管理其 FrameSlot、录制和提交同步对象。

下面的图仅使用 compute queue，包含活跃的 `compute` pass 和外部 `output` Buffer。
`passA`、`passB` 是两帧的回调，`outputA`、`outputB` 是各帧的 `ExternalBufferInfo`。
示例在同一个 Host 线程使用两个独立的 Context。

```cpp
auto snapshot = graph.Build();
DeviceContext contextA(1);
DeviceContext contextB(1);
RenderGraphInstance frameA(snapshot);
RenderGraphInstance frameB(snapshot);
HostFence fenceA;
HostFence fenceB;

const auto submit = [](DeviceContext& context, RenderGraphInstance& frame,
	HostFence& fence, const RenderGraphInstance::PassInfo& pass,
	const RenderGraphInstance::ExternalBufferInfo& output)
{
	ExecuteInfo info;
	info.SetDeviceContext(context);
	info.SetUpPass("compute", pass);
	info.SetUpExternalBuffer("output", output);
	info.SetComputeCompletionFence(fence);
	context.StartFrame();
	frame.Execute(info);
	context.EndFrame();
};

submit(contextA, frameA, fenceA, passA, outputA);
submit(contextB, frameB, fenceB, passB, outputB);
contextA.Wait(fenceA);
contextB.Wait(fenceB);
```

每个 Context 保留其所属线程规则。用提交 fence 的 Context 确认完成，再复用或销毁对应 Instance。
使用多个 queue role 时，确认该帧的所有 Graph completion fence 都已完成。内部资源会跨 Execute 保留。
完成后可以在下次 Execute 时显式选择另一个 Context，并为本次提交提供绑定和 fence。
Swapchain size 改变时，在相关 GPU 工作完成后重建使用该尺寸的 Instance。

`LEARN_VULKAN_GPU_TESTS=1` 的 RenderGraph 测试使用一份快照、两个 Instance 和两个 Context。
每帧使用一个 4 字节的内部 scratch Buffer 和一个 4 字节的外部输出 Buffer，共 16 字节 Buffer
有效载荷。实际内存开销还包含 VMA 分配、驱动对象和各 Context 的提交资源。测试在消费任何一帧的
completion fence 前提交两帧，并分别验证读回结果。同一原生 queue 和不同 queue family 分别报告。

## 类型化资源句柄

构图、外部绑定和调试仍可使用字符串。构建完成后，可在 Host 准备阶段从快照查询
`RenderGraph::BufferHandle` 和 `RenderGraph::ImageHandle`，再把它们捕获到 pass 回调中。
下面假定 `compute` pass 已声明对 `source` Image 和 `result` Buffer 的活跃访问，
`recordCompute` 负责录制应用的 compute 命令。

```cpp
auto snapshot = graph.Build();
const auto sourceHandle = snapshot->GetImageHandle("source");
const auto resultHandle = snapshot->GetBufferHandle("result");
RenderGraphInstance instance(snapshot);

RenderGraphInstance::PassInfo pass;
pass.SetProcess([sourceHandle, resultHandle, recordCompute](RenderGraphInstance::ExecutionContext& context)
{
	Image* source = context.ResolveImage(sourceHandle);
	Buffer* result = context.ResolveBuffer(resultHandle);
	context.RecordCommands([&](CommandBuffer& commands) { recordCompute(commands, *source, *result); });
});
RenderGraphInstance::ExecuteInfo executeInfo;
executeInfo.SetUpPass("compute", pass);
```

查找句柄时，未声明的名称、类型不匹配的名称和没有活跃使用的资源会报错。句柄标识一份快照中的
逻辑资源，因此不同别名的句柄比较不相等。它们在同一个实例中可以解析到同一个物理资源。
`ResolveBuffer` 和 `ResolveImage` 使用当前实例的资源绑定，返回的指针沿用字符串重载的借用规则。
调用者仍须正确声明 pass 的资源访问并保留 GPU 使用的资源。

同一快照构造的多个实例可以复用句柄。源图修改并重建后，旧句柄仍可用于持有旧快照的实例。
解析时会拒绝其他快照的句柄，即使资源名称和索引相同。单独持有句柄只保留快照身份，
快照、实例和 GPU 资源各自遵循原有的生命周期。回调中的解析错误遵循 `Execute()` 的
失败契约，第一批命令成功排入录制后将终止进程。

按每个名称解析 `N` 次计算，字符串重载执行 `N` 次名称表查询。若先取得句柄再解析 `N` 次，
名称表只查询一次。两种重载都通过逻辑记录读取物理索引，再从实例资源表取指针。
句柄重载用一次快照身份比较代替每次解析的名称查询。可以在仓库根目录运行以下命令核对调用路径。
这是 Host 工作量对比，未测量延迟。

```powershell
rg -n -A 9 '::(Resolve(Buffer|Image)|Get(Buffer|Image)(Index|Handle)|_Get(Logical|Named)?(Buffer|Image)(Index)?)\(' src/utility/render_graph
```

## PassGroup 录制测量

在启用 RenderGraph 的 Debug 构建中运行 `learn_vulkan_tests --render-graph-recording-benchmark`。测试用 8 个 graphics PassGroup，每组录制 16 个延后执行的命令。两种模式各预热 8 次并交替测量 41 次。计时覆盖 `Execute()` 的 Host 准备、任务录制、合并和模拟提交，帧管理和 fence 等待在计时外。测试校验各组命令数和校验和，也校验两种模式各提交一次，分别提交 1 个和 8 个原生命令缓冲。

以下数据来自 Windows 10 19045、Intel Core i7-10870H（8 核 16 线程）、MSVC 19.44 x64 Debug。调度器有 4 个线程。数值为 5 次运行的中位数，括号内是各次运行中位数的范围，单位为毫秒。

| 每条命令的 CPU 循环次数 | 默认 | 独立 PassGroup |
| --- | ---: | ---: |
| 0 | 0.440（0.436–0.450） | 0.488（0.486–0.497） |
| 8192 | 5.448（5.422–5.574） | 1.821（1.807–1.863） |

轻量负载启用后 `Execute()` 变慢，重负载启用后变快。默认保留原有分组，由调用者按负载启用并行路径。测试替换 Vulkan 录制和提交入口，结果只评估该 Host 工作负载，未测量实际驱动的录制成本或 GPU 帧时间。

## Dependency 语义

Acquire dependency 必须持有由执行 Graph 的 `DeviceContext` 提交 signal 的 pending semaphore。RenderGraph 在该资源声明 queue 的最早访问 submit wait。

单独用于 release 的 dependency 必须没有 pending signal。RenderGraph 在该资源声明 queue 的最晚访问 submit signal。调用者随后可通过同一个 `DeviceContext` 提交外部 consumer 的 wait。

同一个 dependency 可以同时用于 acquire 和 release：

```text
external producer signal S0
    -> graph first submit waits S0
    -> graph last submit signals S1
    -> external consumer waits S1
```

如果 first 和 last 是同一个 submit，`SubmissionSyncInfo` 会在同一次提交中 wait 旧 semaphore 并 signal 新 semaphore。

多个外部资源可以共享 dependency，但它们必须声明相同的逻辑 queue：

- acquire 聚合到所有关联资源的最早 submit，只 wait 一次；
- release 聚合到所有关联资源的最晚 submit，只 signal 一次；
- 每个资源仍保留独立的 stage、access、layout 和 barrier。

不同逻辑 queue 的资源不能共享一个 binary `QueueDependency`，即使某台设备上两个 role 恰好映射到同一个 `VkQueue`。

## Completion 和回收

调用者必须为 Graph 实际使用的每个 queue role 提供一个可用的 `HostFence`。同时使用 graphics 和 compute 时需要两个不同的 fence。如果 fence 已绑定上一次提交，先用提交该 fence 的 `DeviceContext` 调用 `Wait()` 或用 `Poll()` 确认完成并消费该提交。

consumer wait 成功提交后，旧 binary semaphore 以 consumer queue/version 进入 retired 队列。`DeviceContext::Poll()`、`Wait()`、后续 host fence 完成或 manager 销毁会推进 completed frontier，并回收已覆盖的 semaphore。

外部资源、dependency 和 completion fence 必须存活到相关提交完成。`RenderGraphInstance` 不会等待或追踪 completion fence；调用者必须在再次 Execute 或销毁 instance 前等待相关 fence。Release dependency 在被后续 consumer wait 前不能销毁。

`Execute()` 在执行 pass 回调前检查 Context、队列、fence、外部资源和外部依赖。第一批命令成功排入录制前，
验证或准备失败会向调用者抛出异常。调用者可修正输入并重试。从第一批命令成功排入录制起，
`Execute()` 遇到失败会调用 `std::terminate()`，包括第一批提交失败以及后续批次准备或提交失败。

## 当前限制

- External resource 只能由一个声明的 RenderGraph queue 访问。
- 不支持一个 binary dependency 向多个 queue fan-out。
- 不支持多个 queue 尾端自动 join 成一个 release dependency。
- External queue-family ownership transfer 尚未由 RenderGraph 自动生成；资源应使用同一 family，或由调用者满足相应的 sharing/ownership 要求。
- 调用者必须在同一 RenderGraphInstance 的上一次 Execute 完成后才能再次 Execute 或销毁该 instance。
